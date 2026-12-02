"""Train Lifeisgood with author optimization and unified validation selection."""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml
from data import make_loaders, FastDataLoader
from model import LifeisgoodNet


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
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def require_finite_gradients(model, step):
    bad = [name for name, parameter in model.named_parameters()
           if parameter.grad is not None and
           not torch.isfinite(parameter.grad).all()]
    if bad:
        raise FloatingPointError(
            f"non-finite gradients at step {step}: {', '.join(bad[:8])}")


def finite_training_loaders(loaders, batch_size, workers):
    return [FastDataLoader(loader.dataset, batch_size, workers)
            for loader in loaders]


@torch.no_grad()
def evaluate_metrics(model, loaders, device):
    model.eval(); correct = total = 0; loss_sum = 0.0
    if not isinstance(loaders, (list, tuple)): loaders = [loaders]
    for loader in loaders:
        for batch in loader:
            x, y = batch[:2]; logits = model(x.to(device).unsqueeze(1))
            correct += (logits.argmax(1).cpu() == y).sum().item(); total += y.numel()
            loss_sum += F.cross_entropy(logits, y.to(device), reduction="sum").item()
    if total == 0 or not np.isfinite(loss_sum):
        raise FloatingPointError("empty or non-finite evaluation result")
    model.train()  # released accuracy() restores the parent to train mode
    return correct / total, loss_sum / total


def evaluate(model, loaders, device):
    return evaluate_metrics(model, loaders, device)[0]


def train_once(args):
    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    source = [x.strip() for x in args.source.split(",") if x.strip()]
    target = [x.strip() for x in args.target.split(",") if x.strip()]
    split_seed = args.split_seed
    train_loaders, val_loaders, test_loader, n_classes = make_loaders(
        args.dataset, args.data_root, source, target, split_seed,
        batch_size=args.batch_size, snr_db=args.snr, workers=args.workers,
        input_length=args.input_length, stride=args.stride,
        samples_per_class_domain=(
            args.cwru_samples_per_class_domain if args.dataset == "cwru"
            else args.hust_samples_per_class_domain),
        source_train_fraction=(
            args.cwru_source_train_fraction if args.dataset == "cwru"
            else args.hust_source_train_fraction),
        drop_last=True)
    steps_per_epoch = len(train_loaders[0])
    if any(len(loader) != steps_per_epoch for loader in train_loaders):
        raise ValueError("paired source batches require equal numbers of full batches per domain")
    train_eval_loaders = finite_training_loaders(
        train_loaders, args.batch_size, args.workers)
    model = LifeisgoodNet(
        n_classes=n_classes, n_domains=2, input_length=args.input_length,
        feat_dim=args.feature_dim, keeping=args.keeping,
        descending=args.descending,
        swapping_loss_weight=args.swapping_loss_weight).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    last_loss = 0.0
    validation_history = []
    best_accuracy = float("-inf"); best_loss = float("inf")
    best_epoch = -1; best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch_index, batches in enumerate(zip(*train_loaders)):
            step = (epoch - 1) * steps_per_epoch + batch_index
            x = torch.cat([b[0] for b in batches]).to(device).unsqueeze(1)
            y = torch.cat([b[1] for b in batches]).to(device)
            domains = torch.cat([b[2] for b in batches]).to(device)
            logits, auxiliary = model(x, (y, domains))
            loss = F.cross_entropy(logits, y) + auxiliary
            optimizer.zero_grad()
            if not torch.isfinite(loss).all():
                raise FloatingPointError(
                    f"non-finite total_loss at step {step + 1}: "
                    f"{loss.detach().cpu().tolist()}; terms="
                    f"{dict((name, float(value.cpu())) for name, value in model.last_loss_terms.items())}")
            loss.backward()
            require_finite_gradients(model, step + 1)
            optimizer.step()
            last_loss = float(loss.detach().cpu())
        train_accuracy = evaluate(model, train_eval_loaders, device)
        val_accuracy, val_loss = evaluate_metrics(model, val_loaders, device)
        validation_history.append({
            "epoch": epoch, "step": step + 1,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "source_train_accuracy": train_accuracy,
            "source_validation_accuracy": val_accuracy,
            "source_validation_loss": val_loss,
        })
        if (val_accuracy > best_accuracy or
                (abs(val_accuracy - best_accuracy) < 1e-6 and val_loss < best_loss)):
            best_accuracy, best_loss, best_epoch = val_accuracy, val_loss, epoch
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
    assert best_state is not None
    model.load_state_dict(best_state)
    target_accuracy = evaluate(model, test_loader, device)
    return {
        "model": "Lifeisgood", "seed": args.seed, "split_seed": split_seed, "dataset": args.dataset,
        "source_domains": source, "target_domains": target,
        "input_length": args.input_length, "stride": args.stride,
        "epochs": args.epochs, "steps_per_epoch": steps_per_epoch,
        "steps": args.epochs * steps_per_epoch,
        "batch_size_per_source": args.batch_size,
        "selection_rule": "max_source_validation_accuracy_then_min_loss_within_1e-6",
        "best_epoch": best_epoch,
        "best_source_validation_accuracy": best_accuracy,
        "best_source_validation_loss": best_loss,
        "target_test_accuracy": target_accuracy, "model_score": target_accuracy,
        "validation_history": validation_history,
        "total_loss": last_loss,
        "model_state_dict": best_state}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Lifeisgood manuscript-data training")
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
    p.add_argument("--snr", type=float, default=None); p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--feature-dim", type=int, default=84)
    p.add_argument("--keeping", type=float, default=1.0)
    p.add_argument(
        "--descending", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--swapping-loss-weight", type=float, default=1.0)
    p.add_argument("--seed", type=int, choices=range(1, 6),
                   help="seed for both the data split and model initialization")
    p.add_argument("--split-seed", type=int, choices=range(1, 6),
                   help="alias for --seed")
    p.add_argument("--device", default=None); p.add_argument("--workers", type=int, default=0); p.add_argument("--output-dir", type=Path)
    args = _parse_with_config(p, {
        "input_length": ("data", "input_length"),
        "stride": ("data", "stride"),
        "cwru_samples_per_class_domain": ("data", "cwru", "samples_per_class_domain"),
        "cwru_source_train_fraction": ("data", "cwru", "source_train_fraction"),
        "hust_samples_per_class_domain": ("data", "hust", "samples_per_class_domain"),
        "hust_source_train_fraction": ("data", "hust", "source_train_fraction"),
        "batch_size": ("training", "batch_size_per_source"),
        "epochs": ("training", "epochs"),
        "lr": ("training", "learning_rate"),
        "weight_decay": ("training", "weight_decay"),
        "feature_dim": ("model_params", "feature_dim"),
        "keeping": ("model_params", "keeping"),
        "descending": ("model_params", "descending"),
        "swapping_loss_weight": ("model_params", "swapping_loss_weight"),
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
    args = parse_args(); result = train_once(args); output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True)
    torch.save(result, output / f"lifeisgood_split_seed_{args.split_seed}.pt")
    summary = {k: v for k, v in result.items() if k != "model_state_dict"}
    encoded = json.dumps(summary, ensure_ascii=False, indent=2,
                         allow_nan=False)
    (output / f"lifeisgood_split_seed_{args.split_seed}.json").write_text(encoded, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__": main()
