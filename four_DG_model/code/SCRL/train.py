"""Train SCRL with its indicator stage and unified source-validation selection."""
from __future__ import annotations
import argparse, copy, json, os, random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from data import make_loaders, make_triplet_loader
from model import SCRLNet


def _parse_with_config(parser, mapping, argv=None):
    """Parse this model's YAML, then let explicit CLI options override it."""
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    config_args, _ = config_parser.parse_known_args(argv)
    config_path = config_args.config.expanduser()
    try:
        with config_path.open("r", encoding="utf-8") as stream:
            config = yaml.safe_load(stream) or {}
    except (OSError, yaml.YAMLError) as exc:
        parser.error(f"cannot load config file {config_path}: {exc}")
    if not isinstance(config, dict):
        parser.error(f"config file {config_path} must contain a YAML mapping")

    actions = {action.dest: action for action in parser._actions}
    yaml_defaults = {}
    missing = object()
    for destination, key_path in mapping.items():
        value = config
        for key in key_path:
            if not isinstance(value, dict) or key not in value:
                value = missing
                break
            value = value[key]
        if value is missing:
            continue
        action = actions[destination]
        try:
            if isinstance(action, argparse.BooleanOptionalAction):
                if not isinstance(value, bool):
                    raise ValueError("expected a YAML boolean")
            elif action.type is not None:
                if isinstance(value, list):
                    value = [action.type(str(item)) for item in value]
                else:
                    value = action.type(str(value))
            values = value if isinstance(value, list) else [value]
            if action.choices is not None and any(
                    item not in action.choices for item in values):
                raise ValueError(f"expected one of {list(action.choices)}")
        except (TypeError, ValueError) as exc:
            parser.error(f"invalid YAML value for {'.'.join(key_path)}: {exc}")
        yaml_defaults[destination] = value
    parser.set_defaults(**yaml_defaults)
    return parser.parse_args(argv)


def set_seed(seed):
    if seed is None:
        if os.environ.get("DISABLE_CUDNN") == "1":
            torch.backends.cudnn.enabled = False
        return
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    if os.environ.get("DISABLE_CUDNN") == "1":
        torch.backends.cudnn.enabled = False


def _loss_diagnostics(model):
    terms = getattr(model, "last_loss_terms", {})
    return {name: float(value.cpu()) for name, value in terms.items()}


def _gradient_diagnostics(model):
    parameters = [(name, parameter) for name, parameter in model.named_parameters()
                  if parameter.requires_grad]
    diagnostics = {}
    for loss_name, loss_value in model._last_loss_tensors.items():
        if not loss_value.requires_grad:
            diagnostics[loss_name] = []
            continue
        gradients = torch.autograd.grad(
            loss_value, [parameter for _, parameter in parameters],
            retain_graph=True, allow_unused=True)
        diagnostics[loss_name] = [
            name for (name, _), gradient in zip(parameters, gradients)
            if gradient is not None and not torch.isfinite(gradient).all()
        ][:5]
    return diagnostics


@torch.no_grad()
def evaluate(model, loaders, device, n_classes):
    device = torch.device(device)
    model.to(device); model.eval()
    matrix = torch.zeros(n_classes, n_classes, dtype=torch.long, device=device)
    loss_sum = torch.zeros((), dtype=torch.float64, device=device); total = 0
    if not isinstance(loaders, (list, tuple)): loaders = [loaders]
    for loader in loaders:
        for batch in loader:
            x, y = batch[:2]; y = y.to(device)
            logits = model(x.to(device).unsqueeze(1))
            prediction = logits.argmax(1)
            loss_sum += F.cross_entropy(logits, y, reduction="sum").double()
            total += y.numel()
            matrix += torch.bincount(
                y * n_classes + prediction, minlength=n_classes * n_classes
            ).reshape(n_classes, n_classes)
    matrix = matrix.cpu(); loss_sum = loss_sum.item()
    accuracy = matrix.diag().sum().item() / max(matrix.sum().item(), 1)
    if total == 0 or not np.isfinite(loss_sum):
        raise FloatingPointError("empty or non-finite evaluation result")
    scores = []
    for index in range(n_classes):
        tp = matrix[index, index].float()
        fp = matrix[:, index].sum().float() - tp
        fn = matrix[index].sum().float() - tp
        scores.append((2 * tp / (2 * tp + fp + fn).clamp_min(1)).item())
    return accuracy, float(np.mean(scores)), loss_sum / max(total, 1)


def evaluation_device(args, train_device):
    return torch.device(train_device if args.eval_device == 'train' else 'cpu')


def build_data(args):
    source = [x.strip() for x in args.source.split(",") if x.strip()]
    target = [x.strip() for x in args.target.split(",") if x.strip()]
    split_seed = args.split_seed
    loaders = make_loaders(
        args.dataset, args.data_root, source, target, split_seed,
        batch_size=args.batch_size, snr_db=args.snr, workers=args.workers,
        input_length=args.input_length, stride=args.stride,
        samples_per_class_domain=(
            args.cwru_samples_per_class_domain if args.dataset == "cwru"
            else args.hust_samples_per_class_domain),
        source_train_fraction=(
            args.cwru_source_train_fraction if args.dataset == "cwru"
            else args.hust_source_train_fraction),
        drop_last=True, infinite=False, class_balanced=True,
        pool_sources=True)
    return source, target, loaders


def prepare_indicator(args, train_loaders, n_classes, device, val_loaders=None):
    model = SCRLNet(
        n_classes=n_classes, n_domains=2, input_length=args.input_length,
        feat_dim=args.feature_dim, sigma=args.sigma, q=args.gce_q,
        xi=args.triplet_margin, alpha=args.factor_weight,
        beta=args.triplet_weight, mask_ratio=args.mask_ratio).to(device)
    model.indicator_epochs = args.indicator_epochs
    model.indicator_lr = args.lr
    model.indicator_batch_size = args.batch_size
    model.indicator_scheduler_step_size = args.scheduler_step_size
    model.indicator_scheduler_gamma = args.scheduler_gamma
    model.pretrain(train_loaders, device, val_loaders,
                   evaluation_device=evaluation_device(args, device))
    return {
        "encoder": copy.deepcopy(model.indicator_encoder.state_dict()),
        "classifier": copy.deepcopy(model.indicator.state_dict()),
        "pool_x": model._pool_x.clone(), "pool_y": model._pool_y.clone(),
        "pool_prob": model._pool_prob.clone(),
        "validation_history": model.indicator_history,
    }


def run_trial(args, trial, source, target, loaders, indicator_state, device):
    train_loaders, val_loaders, test_loader, n_classes = loaders
    trial_seed = args.seed
    set_seed(trial_seed)
    model = SCRLNet(
        n_classes=n_classes, n_domains=2, input_length=args.input_length,
        feat_dim=args.feature_dim, sigma=args.sigma, q=args.gce_q,
        xi=args.triplet_margin, alpha=args.factor_weight,
        beta=args.triplet_weight, mask_ratio=args.mask_ratio).to(device)
    model.indicator_encoder.load_state_dict(indicator_state["encoder"])
    model.indicator.load_state_dict(indicator_state["classifier"])
    for parameter in list(model.indicator_encoder.parameters()) + list(model.indicator.parameters()):
        parameter.requires_grad_(False)
    model.indicator_encoder.eval(); model.indicator.eval()
    model._pool_x = indicator_state["pool_x"]
    model._pool_y = indicator_state["pool_y"]
    model._pool_prob = indicator_state["pool_prob"]
    triplet_loader = make_triplet_loader(
        indicator_state, args.batch_size, args.workers, args.sigma,
        persistent_workers=args.persistent_workers, seed=trial_seed)
    eval_device = evaluation_device(args, device)

    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr,
        weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=args.scheduler_step_size,
        gamma=args.scheduler_gamma)
    best_accuracy = float("-inf"); best_validation_loss = float("inf")
    best_epoch = -1; best_state = None
    last_loss = 0.0
    validation_history = []
    for epoch in range(args.epochs):
        # The default evaluation device is also the training device, avoiding
        # per-epoch model transfers; explicit CPU evaluation remains supported.
        model.to(device); model.train()
        epoch_classification_losses = []
        lr_used = optimizer.param_groups[0]["lr"]
        for batch_index, (x, aug, pos, neg, y) in enumerate(triplet_loader, start=1):
            x = x.to(device); y = y.to(device)
            optimizer.zero_grad()
            model(x, (y, None, aug.to(device),
                      pos.to(device), neg.to(device)))
            loss = model.last_total_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "SCRL loss became non-finite at "
                    f"epoch {epoch + 1}, batch {batch_index}: "
                    f"{_loss_diagnostics(model)}"
                )
            diagnose_gradients = os.environ.get("SCRL_DIAGNOSE_GRADIENTS") == "1"
            loss.backward(retain_graph=diagnose_gradients)
            bad_gradients = [
                name for name, parameter in model.named_parameters()
                if parameter.requires_grad and parameter.grad is not None
                and not torch.isfinite(parameter.grad).all()
            ]
            if bad_gradients:
                component_gradients = (_gradient_diagnostics(model)
                                       if diagnose_gradients else {})
                raise FloatingPointError(
                    "SCRL gradients became non-finite at "
                    f"epoch {epoch + 1}, batch {batch_index}: "
                    f"{bad_gradients[:5]}; losses={_loss_diagnostics(model)}; "
                    f"component_gradients={component_gradients}"
                )
            optimizer.step()
            last_loss = float(loss.detach().cpu())
            epoch_classification_losses.append(
                float(model.last_classification_loss.cpu()))
        scheduler.step()
        average_classification_loss = float(np.mean(epoch_classification_losses))
        val_accuracy, val_f1, val_loss = evaluate(
            model, val_loaders, eval_device, n_classes)
        validation_history.append({"epoch": epoch + 1,
                                   "learning_rate_used": lr_used,
                                   "learning_rate_next": optimizer.param_groups[0]["lr"],
                                   "source_validation_accuracy": val_accuracy,
                                   "source_validation_macro_f1": val_f1,
                                   "source_validation_loss": val_loss,
                                   "training_classification_loss": average_classification_loss})
        if (val_accuracy > best_accuracy or
                (abs(val_accuracy - best_accuracy) < 1e-6 and
                 val_loss < best_validation_loss)):
            best_accuracy, best_validation_loss = val_accuracy, val_loss
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
    assert best_state is not None
    model.load_state_dict(best_state)
    target_accuracy, target_f1, _ = evaluate(
        model, test_loader, eval_device, n_classes)
    return {
        "model": "SCRL", "trial": trial + 1, "seed": trial_seed,
        "split_seed": args.split_seed,
        "dataset": args.dataset, "source_domains": source, "target_domains": target,
        "input_length": args.input_length, "stride": args.stride,
        "indicator_epochs": args.indicator_epochs, "epochs": args.epochs,
        "indicator_validation_history": indicator_state["validation_history"],
        "indicator_weight_rule": "last_epoch_as_author_pipeline",
        "reconstruction_basis": {
            "amplitude": "paper_eq_2_to_5_real_DFT_conjugate_Gaussian_bins",
            "residual_and_indicator_loop": "ifuturekk/AIRNet@0e7dfc2a6858b045f8ef3bd8eb49062fc0f2e6bb",
            "raw_loader": "shuffle=True,drop_last=True,workers=0",
            "entropy_loader": "shuffle=False,drop_last=False,workers=0",
            "unpublished_original_equivalence_claimed": False},
        "batch_size_total": args.batch_size, "sigma": args.sigma,
        "steps_per_epoch": len(triplet_loader),
        "training_device": str(device), "evaluation_device": str(eval_device),
        "workers": args.workers,
        "persistent_workers": bool(args.persistent_workers and args.workers > 0),
        "cpu_threads": torch.get_num_threads(),
        "cuda_launch_blocking": os.environ.get("CUDA_LAUNCH_BLOCKING", "0"),
        "triplet_margin": args.triplet_margin,
        "selection_rule": "max_source_validation_accuracy_then_min_loss_within_1e-6",
        "best_epoch": best_epoch,
        "best_source_validation_accuracy": best_accuracy,
        "best_source_validation_loss": best_validation_loss,
        "target_test_accuracy": target_accuracy,
        "target_test_macro_f1": target_f1, "model_score": target_accuracy,
        "validation_history": validation_history, "total_loss": last_loss,
        "model_state_dict": {
            k: v.detach().cpu() for k, v in best_state.items()
        }}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="SCRL manuscript-data training")
    p.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.yaml"),
        help="YAML config path (explicit CLI values override YAML values)")
    p.add_argument("--dataset", choices=["cwru", "hust"], required=True)
    p.add_argument("--data-root", required=True); p.add_argument("--source", required=True); p.add_argument("--target", required=True)
    p.add_argument("--input-length", type=int, default=1024); p.add_argument("--stride", type=int, default=1124)
    p.add_argument("--cwru-samples-per-class-domain", type=int, default=100)
    p.add_argument("--cwru-source-train-fraction", type=float, default=0.6)
    p.add_argument("--hust-samples-per-class-domain", type=int, default=150)
    p.add_argument("--hust-source-train-fraction", type=float, default=0.7)
    p.add_argument("--snr", type=float, default=None); p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--indicator-epochs", type=int, default=20); p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--repeats", type=int, default=1); p.add_argument("--sigma", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--validation-interval-epochs", type=int, default=1)
    p.add_argument("--scheduler-step-size", type=int, default=100)
    p.add_argument("--scheduler-gamma", type=float, default=0.5)
    p.add_argument("--feature-dim", type=int, default=32)
    p.add_argument("--gce-q", type=float, default=0.7)
    p.add_argument("--triplet-margin", type=float, default=0.001,
                   help="paper margin explicitly selected by user over released script's 1e-10")
    p.add_argument("--factor-weight", type=float, default=1.0)
    p.add_argument("--triplet-weight", type=float, default=1.0)
    p.add_argument("--mask-ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, choices=range(1, 6),
                   help="seed for both the data split and model initialization")
    p.add_argument("--split-seed", type=int, choices=range(1, 6),
                   help="alias for --seed")
    p.add_argument("--device", default=None)
    p.add_argument("--eval-device", choices=['train', 'cpu'], default='train')
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--persistent-workers", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--cpu-threads", type=int, default=4,
                   help="CPU thread default when OMP_NUM_THREADS is not set externally")
    p.add_argument("--output-dir", type=Path)
    args = _parse_with_config(p, {
        "input_length": ("data", "input_length"),
        "stride": ("data", "stride"),
        "cwru_samples_per_class_domain": ("data", "cwru", "samples_per_class_domain"),
        "cwru_source_train_fraction": ("data", "cwru", "source_train_fraction"),
        "hust_samples_per_class_domain": ("data", "hust", "samples_per_class_domain"),
        "hust_source_train_fraction": ("data", "hust", "source_train_fraction"),
        "batch_size": ("training", "batch_size_total"),
        "workers": ("training", "num_workers"),
        "persistent_workers": ("training", "persistent_workers"),
        "eval_device": ("training", "evaluation_device"),
        "cpu_threads": ("training", "cpu_threads"),
        "indicator_epochs": ("training", "indicator_epochs"),
        "epochs": ("training", "main_epochs"),
        "repeats": ("training", "repeats"),
        "validation_interval_epochs": ("training", "validation_frequency_epochs"),
        "lr": ("training", "learning_rate"),
        "weight_decay": ("training", "weight_decay"),
        "scheduler_step_size": ("training", "scheduler", "step_size_epochs"),
        "scheduler_gamma": ("training", "scheduler", "gamma"),
        "feature_dim": ("model_params", "feature_dim"),
        "sigma": ("model_params", "sigma"),
        "gce_q": ("model_params", "gce_q"),
        "triplet_margin": ("model_params", "triplet_margin"),
        "factor_weight": ("model_params", "factor_weight"),
        "triplet_weight": ("model_params", "triplet_weight"),
        "mask_ratio": ("model_params", "mask_ratio"),
    }, argv=argv)
    if args.seed is not None and args.split_seed is not None and args.seed != args.split_seed:
        p.error("--seed and --split-seed must match")
    args.seed = args.seed if args.seed is not None else args.split_seed
    if args.seed is None:
        p.error("--seed is required")
    args.split_seed = args.seed
    if args.output_dir is None:
        domains = f"{args.source.replace(',', '_')}_to_{args.target.replace(',', '_')}"
        variant = "clean" if args.snr is None else f"snr_{args.snr:g}"
        args.output_dir = (Path(__file__).resolve().parent / "outputs" / args.dataset /
                           domains / variant / f"seed_{args.seed}")
    return args



def main():
    # User-authorized runtime acceleration; retain externally set values.
    os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "0")
    args = parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", str(args.cpu_threads))
    cpu_threads = int(os.environ['OMP_NUM_THREADS'])
    if cpu_threads <= 0 or args.workers < 0:
        raise ValueError("CPU threads must be positive and workers must be nonnegative")
    # Setting OMP_NUM_THREADS after importing torch may be too late on its
    # own. Apply the selected thread count to PyTorch explicitly as well.
    torch.set_num_threads(cpu_threads)
    set_seed(args.seed)
    if args.validation_interval_epochs != 1:
        raise ValueError("source validation is required after every epoch; interval must be 1")
    if args.scheduler_step_size <= 0:
        raise ValueError("scheduler_step_size must be positive")
    torch.autograd.set_detect_anomaly(os.environ.get("AUTOGRAD_ANOMALY") == "1")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    source, target, loaders = build_data(args)
    n_classes = loaders[3]
    indicator_state = prepare_indicator(args, loaders[0], n_classes, device, loaders[1])
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    records = []
    for trial in range(args.repeats):
        result = run_trial(args, trial, source, target, loaders, indicator_state, device)
        state = result.pop("model_state_dict")
        torch.save({
            **result, "flag": "best",
            "epoch": result["best_epoch"], "model_state_dict": state,
        }, output / f"scrl_trial_{trial + 1}_best.pt")
        records.append(result)
    accuracies = [record["target_test_accuracy"] for record in records]
    summary = {"model": "SCRL", "seed": args.seed,
               "split_seed": args.split_seed, "runs": records,
               "mean_target_accuracy": float(np.mean(accuracies)),
               "std_target_accuracy": float(np.std(accuracies)),
               "model_score": float(np.mean(accuracies))}
    serialized = json.dumps(
        summary, ensure_ascii=False, indent=2, allow_nan=False
    )
    (output / "scrl_summary.json").write_text(serialized, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__": main()
