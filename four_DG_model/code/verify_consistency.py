"""Verify the four independent domain-generalization training protocols."""
from __future__ import annotations
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import scipy.io as sio
import torch
import yaml

ROOT = Path(__file__).resolve().parent

MODELS = ('DIS', 'DOGE_DARM', 'DOGE_Lifeisgood', 'SCRL')


def load_training(name):
    # Each train module resolves its own local imports, never another model's.
    folder = ROOT / name
    saved = {key: sys.modules.pop(key, None) for key in
             ('data', 'model', 'train', 'layers', 'indicator', 'CIR_data_utils')}
    sys.path.insert(0, str(folder))
    try:
        spec = importlib.util.spec_from_file_location(f'train_audit_{name}', folder / 'train.py')
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
        for key, value in saved.items():
            sys.modules.pop(key, None)
            if value is not None:
                sys.modules[key] = value
    return module


def audit_layout_defaults():
    for name in MODELS:
        folder = ROOT / name
        launcher = (ROOT.parent / f'run_{name}_full.sh').read_text(encoding='utf-8')
        assert 'run_remote_seed_repeat2.sh' not in launcher, name
        assert f'MODEL="{name}"' in launcher and 'run_once()' in launcher
        for filename in ('data.py', 'model.py', 'train.py', 'config.yaml'):
            assert (folder / filename).is_file() and not (folder / filename).is_symlink()
        for filename in ('data.py', 'train.py'):
            tree = ast.parse((folder / filename).read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    assert not (node.module or '').startswith(('DIS.', 'SCRL.', 'DOGE_', 'benchmark_'))
        training = load_training(name)
        args = training.parse_args(['--dataset', 'cwru', '--data-root', 'unused',
                                    '--source', '0,1', '--target', '2,3', '--split-seed', '2'])
        assert (args.input_length, args.stride) == (1024, 1124)
        assert (args.cwru_samples_per_class_domain, args.hust_samples_per_class_domain) == (100, 150)
        assert (args.cwru_source_train_fraction, args.hust_source_train_fraction) == (.6, .7)
        if name == 'DIS':
            assert (args.teacher_epochs, args.epochs, args.batch_size) == (100, 100, 32)
            assert (args.lr, args.momentum, args.weight_decay) == (.01, .9, .0005)
            assert args.lr_decay_fractions == [.7, .9] and args.validation_interval_epochs == 1
        elif name == 'SCRL':
            configured_repeats = yaml.safe_load((folder / 'config.yaml').read_text(encoding='utf-8'))['training']['repeats']
            assert (args.indicator_epochs, args.epochs, args.repeats, args.batch_size) == (20, 100, configured_repeats, 128)
            assert args.repeats >= 1
            assert (args.lr, args.scheduler_step_size, args.scheduler_gamma) == (.01, 100, .5)
            assert (args.sigma, args.gce_q, args.triplet_margin) == (2., .7, .001)
            assert args.workers == 4 and args.persistent_workers
            assert args.eval_device == 'train' and args.cpu_threads == 4
        else:
            assert (args.epochs, args.batch_size, args.lr) == (100, 32, .001)
            assert args.weight_decay == 0
        assert args.seed == args.split_seed == 2
        assert 'SEEDS=(1 2 3 4 5)' in launcher and 'TRIALS=(1)' in launcher
        assert '--seed "$experiment_seed"' in launcher
        # Every mapped YAML setting must enter CLI parsing and CLI must win.
        tree = ast.parse((folder / 'train.py').read_text(encoding='utf-8'))
        mapping = next(ast.literal_eval(node.args[1]) for node in ast.walk(tree)
                       if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                       and node.func.id == '_parse_with_config')
        config = yaml.safe_load((folder / 'config.yaml').read_text(encoding='utf-8'))
        for key, path in mapping.items():
            value = config
            for component in path:
                value = value[component]
            assert getattr(args, key) == value, (name, key)
        override = training.parse_args(['--dataset', 'cwru', '--data-root', 'unused',
            '--source', '0,1', '--target', '2,3', '--split-seed', '2', '--lr', '0.123'])
        assert override.lr == .123
        print(f'{name}: independent imports, YAML/CLI defaults and schedule OK', flush=True)


def synthetic_dataset(root):
    # Identical signals intentionally force validation-accuracy ties.
    signal = np.linspace(-1, 1, 100 * 1124, dtype=np.float64)[:, None]
    for domain in ('d0', 'd1', 'd2', 'd3'):
        folder = root / domain; folder.mkdir(parents=True)
        for name in ('B007_0', 'IR0070'):
            sio.savemat(folder / f'{name}.mat', {'X099_DE_time': signal})


def audit_synthetic(root):
    for name in MODELS:
        make_loaders = load_training(name).make_loaders
        data = make_loaders.__globals__
        train, val, test, classes = make_loaders('cwru', root,
            ['d0', 'd1'], ['d2', 'd3'], 2, batch_size=32, drop_last=True,
            pool_sources=True, class_balanced=True) if name == 'SCRL' else make_loaders(
                'cwru', root, ['d0', 'd1'], ['d2', 'd3'], 2, batch_size=32, drop_last=True)
        assert classes == 2
        assert len(test.dataset) == 400
        assert sum(len(loader.dataset) for loader in val) == 160
        assert sum(len(loader.dataset) for loader in train) == 240
        if name == 'SCRL':
            pool_x, pool_y, _ = train[0].dataset.tensors
            triplets = data['make_triplet_loader'](
                {'pool_x': pool_x, 'pool_y': pool_y,
                 'pool_prob': torch.full((len(pool_y), 2), 0.5)}, 128, 0, 2, seed=2)
            train.append(triplets)
        for loader in train:
            for _ in range(2):
                indices = [index for batch in loader.batch_sampler for index in batch]
                assert len(indices) == len(set(indices))
                assert len(indices) == len(loader.dataset) // loader.batch_size * loader.batch_size
                assert len(list(loader.sampler)) == len(loader.dataset)
        x = train[0].dataset.tensors[0]
        assert x.min() >= 0 and x.max() <= 1
        for sources, targets in ((['d0', 'd0'], ['d2', 'd3']), (['d0'], ['d2', 'd3']),
                                 (['d0', 'd1'], ['d1', 'd2'])):
            try:
                make_loaders('cwru', root, sources, targets, 2, batch_size=32)
            except ValueError:
                pass
            else:
                raise AssertionError('invalid domain configuration accepted')
        # Noise and normalization must agree with MDSCNet's calculation.
        raw = np.sin(np.arange(1024) / 11.)
        np.random.seed(14)
        actual = data['_minmax'](data['_awgn'](raw, -5, np.random))
        np.random.seed(14)
        expected = raw + np.random.normal(0, np.sqrt(np.mean(raw**2) / 10**(-.5)), raw.shape)
        expected = (expected - expected.min()) / (expected.max() - expected.min())
        np.testing.assert_array_equal(actual, expected)
        print(f'{name}: synthetic counts, windows, source split and AWGN OK', flush=True)


def audit_real(root):
    sys.path.insert(0, str(ROOT.parents[1]))
    from MDSCNet.datasets.Get_CWRU_data import Data as CWRUData
    from MDSCNet.datasets.Get_HUST_data import Data as HUSTData
    maps = {'cwru': {'B007_':'0','B014_':'1','B021_':'2','IR007':'3','IR014':'4','IR021':'5',
                     'norma':'6','OR007':'7','OR014':'8','OR021':'9'},
            'hust': {'H':'0','0.5X_B':'1','0.5X_C':'2','0.5X_I':'3','0.5X_O':'4',
                     'B':'5','C':'6','I':'7','O':'8'}}
    model_loaders = {name: load_training(name).make_loaders for name in MODELS}
    for dataset, cls, domain_names, count, frac, expected_classes in (
        ('cwru', CWRUData, ['0','1','2','3'], 100, .6, 10),
        ('hust', HUSTData, ['25Hz','40Hz','60Hz','75Hz'], 150, .7, 9)):
        data_root = root / dataset.upper()
        for seed in (1, 2, 3, 4, 5):
            reference = cls(sample_num=count, sample_len=1024, file_dir=str(data_root),
                source=domain_names[:2], target=domain_names[2:], split=1-frac,
                ch_map=maps[dataset], seed=seed, SINR=None, batch_size=32)
            rx, rv, ry, rvy = reference.get_data()
            rt, rty = reference.get_data_test()
            expected = [torch.tensor(array, dtype=torch.float32) for array in (rx, rv, rt)]
            expected_labels = [torch.tensor(np.asarray(array).astype(int), dtype=torch.long)
                               for array in (ry, rvy, rty)]
            for name in MODELS:
                train, val, test, classes = model_loaders[name](dataset, data_root,
                    domain_names[:2], domain_names[2:], seed, batch_size=32)
                assert classes == expected_classes
                actual = [torch.cat([dl.dataset.tensors[0] for dl in train]),
                          torch.cat([dl.dataset.tensors[0] for dl in val]), test.dataset.tensors[0]]
                actual_labels = [torch.cat([dl.dataset.tensors[1] for dl in train]),
                                 torch.cat([dl.dataset.tensors[1] for dl in val]), test.dataset.tensors[1]]
                for a, b in zip(actual, expected):
                    assert torch.equal(a, b), (name, dataset, seed, 'MDSCNet signal mismatch', (a-b).abs().max())
                for a, b in zip(actual_labels, expected_labels):
                    assert torch.equal(a, b), (name, dataset, seed, 'MDSCNet class ID mismatch')
            print(f'{dataset.upper()}: four independent pipelines exactly match MDSCNet tensors/labels, split seed {seed}', flush=True)


def probe_entrypoint(name, data_root, output, training_seed=2, device='cpu'):
    torch.set_num_threads(2)
    module = load_training(name)
    events = []; reloaded = []; target_ids = set()
    original_loaders = module.make_loaders
    evaluation_calls = []
    source_validation_ids = set()
    def tracked_loaders(*args, **kwargs):
        result = original_loaders(*args, **kwargs)
        target_ids.add(id(result[2].dataset))
        source_validation_ids.update(id(loader.dataset) for loader in result[1])
        return result
    module.make_loaders = tracked_loaders
    if name in ('DOGE_DARM', 'DOGE_Lifeisgood'):
        original_metrics = module.evaluate_metrics
        def tracked_metrics(model, loaders, device):
            first = loaders[0] if isinstance(loaders, (list, tuple)) else loaders
            dataset_id = id(first.dataset)
            evaluation_calls.append('target' if dataset_id in target_ids else
                                    'source_validation' if dataset_id in source_validation_ids
                                    else 'source_train')
            return original_metrics(model, loaders, device)
        module.evaluate_metrics = tracked_metrics
    original_iter = torch.utils.data.DataLoader.__iter__
    def tracked_iter(loader):
        # FastDataLoader creates its underlying iterator at construction;
        # iteration of actual target samples is tracked at wrapper level below.
        if id(loader.dataset) in target_ids:
            events.append('target')
        return original_iter(loader)
    torch.utils.data.DataLoader.__iter__ = tracked_iter
    if name in ('DOGE_DARM', 'DOGE_Lifeisgood'):
        fast = module.FastDataLoader; original_fast_iter = fast.__iter__
        def tracked_fast(loader):
            if id(loader.dataset) in target_ids:
                events.append('target')
            yield from original_fast_iter(loader)
        fast.__iter__ = tracked_fast
    # Patch concrete step methods, leaving real optimization unchanged.
    for cls in (torch.optim.Adam, torch.optim.SGD):
        prior = cls.step
        def step(self, *args, _prior=prior, **kwargs):
            events.append('update')
            return _prior(self, *args, **kwargs)
        cls.step = step
    original_load = torch.nn.Module.load_state_dict
    def load(self, state, *args, **kwargs):
        events.append('reload'); reloaded.append({key:value.detach().cpu().clone() for key,value in state.items()})
        return original_load(self, state, *args, **kwargs)
    torch.nn.Module.load_state_dict = load
    options = ['--dataset','cwru','--data-root',str(data_root),'--source','d0,d1','--target','d2,d3',
               '--seed',str(training_seed),'--device',device,'--workers','0','--output-dir',str(output)]
    if name == 'DIS':
        options += ['--teacher-epochs','2','--epochs','2']
        expected_updates = 12
    elif name == 'SCRL':
        options += ['--indicator-epochs','1','--epochs','2','--repeats','1']
        expected_updates = 3  # 240 pooled samples, floor(240/128)=1 per epoch
    else:
        options += ['--epochs','2']
        expected_updates = 6
    sys.argv = [str(ROOT / name / 'train.py'), *options]
    module.main()
    result_file = next(output.glob('*.json'))
    record = json.loads(result_file.read_text(encoding='utf-8'))
    if name == 'SCRL':
        record = record['runs'][0]
    assert record['seed'] == training_seed
    history = record['validation_history']
    if name in ('DOGE_DARM', 'DOGE_Lifeisgood'):
        assert [row['step'] for row in history] == [3, 6]
        assert evaluation_calls == ['source_train', 'source_validation'] * len(history) + ['target'], evaluation_calls
        (output / 'evaluation_order.json').write_text(json.dumps(evaluation_calls), encoding='utf-8')
    else:
        assert [row['epoch'] for row in history] == [1, 2]
    assert events.count('update') == expected_updates, (name, events)
    assert events.count('target') == 1, (name, events)
    position = events.index('target')
    assert 'update' not in events[position:]
    assert events[position-1] == 'reload', (name, events)
    best = min(history, key=lambda row: (-row['source_validation_accuracy'], row['source_validation_loss']))
    assert record['best_epoch'] == best['epoch']
    assert record['best_source_validation_loss'] == best['source_validation_loss']
    assert len({row['source_validation_accuracy'] for row in history}) == 1, 'tie case was not exercised'
    saved = torch.load(next(output.glob('*.pt')), map_location='cpu', weights_only=False)
    for key, value in saved['model_state_dict'].items():
        assert torch.equal(value, reloaded[-1][key]), (name, key, 'saved checkpoint differs from tested model')
    assert all(not any('target' in key for key in row) for row in history)
    (output / 'protocol_trace.txt').write_text(','.join(events), encoding='utf-8')
    print(f'{name}: real updates, tie-break, best reload and target-only-after-training verified', flush=True)


def smoke(root, output):
    for name in MODELS:
        destination = output / name; destination.mkdir(parents=True, exist_ok=True)
        result = subprocess.run([sys.executable, str(__file__), '--entrypoint-probe', name,
                str(root), str(destination)], text=True, encoding='utf-8', errors='replace',
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
        (destination / 'smoke.log').write_text(result.stdout, encoding='utf-8')
        if result.returncode:
            raise RuntimeError(result.stdout)
        print(result.stdout.splitlines()[-1], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--synthetic-data', action='store_true')
    parser.add_argument('--smoke-train', action='store_true')
    parser.add_argument('--real-data-root', type=Path)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'protocol_check_results')
    parser.add_argument('--entrypoint-probe', nargs=3, metavar=('MODEL','DATA','OUTPUT'))
    args = parser.parse_args()
    if args.entrypoint_probe:
        name, data, output = args.entrypoint_probe
        probe_entrypoint(name, Path(data), Path(output)); return
    torch.set_num_threads(2)
    started = time.time(); args.output_dir.mkdir(parents=True, exist_ok=True)
    audit_layout_defaults()
    with tempfile.TemporaryDirectory(prefix='four_model_audit_') as temporary:
        root = Path(temporary); synthetic_dataset(root)
        if args.synthetic_data: audit_synthetic(root)
        if args.smoke_train: smoke(root, args.output_dir / 'smoke')
    if args.real_data_root: audit_real(args.real_data_root.resolve())
    report = {'status':'PROTOCOL_CHECKS_PASSED',
              'models':list(MODELS), 'synthetic_data':args.synthetic_data,
              'smoke_train':args.smoke_train, 'real_data':bool(args.real_data_root),
              'elapsed_seconds':time.time()-started,
              'implementation_sha256': {
                  f'{name}/{filename}': hashlib.sha256((ROOT/name/filename).read_bytes()).hexdigest()
                  for name in MODELS for filename in
                  (('data.py','model.py','train.py','config.yaml','layers.py','CIR_data_utils.py','indicator.py')
                   if name == 'SCRL' else ('data.py','model.py','train.py','config.yaml'))}}
    (args.output_dir / 'audit_result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('TRAINING PROTOCOL CHECKS PASSED', flush=True)


if __name__ == '__main__':
    main()
