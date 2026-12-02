"""Train DIS with its two stages and unified source-validation selection."""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml
from data import make_loaders
from model import DISNet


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


def make_optimizer(model, args):
    parameters = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.SGD(parameters, lr=args.lr, momentum=args.momentum,
                           weight_decay=args.weight_decay, nesterov=True)


def finite_training_loaders(loaders, batch_size, workers):
    return [DataLoader(loader.dataset, batch_size=batch_size, shuffle=False,
                       num_workers=workers, drop_last=False)
            for loader in loaders]


def require_finite(name, value, epoch, step):
    if not torch.isfinite(value).all():
        raise FloatingPointError(
            f"non-finite {name} at epoch {epoch}, step {step}: "
            f"{value.detach().cpu().tolist()}")


def require_finite_gradients(model, epoch, step):
    bad = [name for name, parameter in model.named_parameters()
           if parameter.grad is not None and
           not torch.isfinite(parameter.grad).all()]
    if bad:
        raise FloatingPointError(
            f"non-finite gradients at epoch {epoch}, step {step}: "
            f"{', '.join(bad[:8])}")


def train_once(args):
    set_seed(args.seed)
    if args.validation_interval_epochs != 1:
        raise ValueError("source validation is required after every epoch; interval must be 1")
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
        train_loaders, 64, args.workers)
    val_eval_loaders = finite_training_loaders(
        val_loaders, 64, args.workers)
    test_eval_loader = finite_training_loaders(
        [test_loader], 64, args.workers)[0]
    model = DISNet(
        n_classes=n_classes, n_domains=2, input_length=args.input_length,
        lambda_kd=args.alpha, lambda_domain=args.beta,
        lambda_d_adv=args.lambda_d_adv,
        lambda_cls_adv=args.lambda_cls_adv,
        lambda_reg=args.lambda_cosine, grl_weight=args.grl_weight).to(device)

    # Stage 1 is the author's domain-supervised teacher pretraining.
    model.teacher_epochs = args.teacher_epochs
    model.pretrain(
        train_loaders, device, lr=args.lr, momentum=args.momentum,
        weight_decay=args.weight_decay,
        validation_loaders=val_eval_loaders,
    )

    # Match author lifecycle: teacher starts in eval; source evaluation
    # restores the parent (including the teacher) to train after epoch 1.
    # Teacher parameters get no student gradient, but BN buffers then update.
    optimizer = make_optimizer(model, args)
    best_valid_accuracy = float("-inf"); best_valid_loss = float("inf")
    best_epoch = -1; best_state = None
    last_loss = 0.0; validation_history = []
    for epoch in range(args.epochs):
        for step, batches in enumerate(zip(*train_loaders)):
            x = torch.cat([b[0] for b in batches]).to(device).unsqueeze(1)
            y = torch.cat([b[1] for b in batches]).to(device)
            domains = torch.cat([b[2] for b in batches]).to(device)
            logits, auxiliary = model(x, (y, domains))
            classification = F.cross_entropy(logits, y)
            loss = classification + auxiliary
            for name, value in {"classification": classification,
                                **model.last_loss_terms,
                                "auxiliary": auxiliary,
                                "total_loss": loss}.items():
                require_finite(name, value, epoch + 1, step + 1)
            optimizer.zero_grad(); loss.backward()
            require_finite_gradients(model, epoch + 1, step + 1)
            optimizer.step()
            last_loss = float(loss.detach().cpu())
        lr_used = optimizer.param_groups[0]["lr"]
        # The released script decays the student LR after epochs 70% and 90%.
        if epoch in {int(args.epochs * fraction)
                     for fraction in args.lr_decay_fractions}:
            for group in optimizer.param_groups: group["lr"] *= 0.1
        # The released DIS evaluation loaders use batch_size=64.
        train_accuracy = evaluate(model, train_eval_loaders, device)
        val_accuracy, val_loss = evaluate_metrics(model, val_eval_loaders, device)
        validation_history.append({
            "epoch": epoch + 1,
            "learning_rate_used": lr_used,
            "learning_rate_next": optimizer.param_groups[0]["lr"],
            "source_train_accuracy": train_accuracy,
            "source_validation_accuracy": val_accuracy,
            "source_validation_loss": val_loss,
        })
        if (val_accuracy > best_valid_accuracy or
                (abs(val_accuracy - best_valid_accuracy) < 1e-6 and
                 val_loss < best_valid_loss)):
            best_valid_accuracy, best_valid_loss = val_accuracy, val_loss
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    target_accuracy = evaluate(model, test_eval_loader, device)
    return {
        "model": "DIS", "seed": args.seed, "split_seed": split_seed, "dataset": args.dataset,
        "source_domains": source, "target_domains": target,
        "input_length": args.input_length, "stride": args.stride,
        "teacher_epochs": args.teacher_epochs, "student_epochs": args.epochs,
        "teacher_validation_history": model.teacher_validation_history,
        "teacher_weight_rule": "last_epoch_as_author_pipeline",
        "steps_per_epoch": steps_per_epoch,
        "batch_size_per_source": args.batch_size,
        "selection_rule": "max_source_validation_accuracy_then_min_loss_within_1e-6",
        "best_epoch": best_epoch,
        "best_source_validation_accuracy": best_valid_accuracy,
        "best_source_validation_loss": best_valid_loss,
        "target_test_accuracy": target_accuracy,
        "model_score": target_accuracy,
        "validation_history": validation_history,
        "total_loss": last_loss,
        "model_state_dict": best_state}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="DIS manuscript-data training")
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
    p.add_argument("--teacher-epochs", type=int, default=100)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--validation-interval-epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--momentum", type=float, default=0.9); p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--lr-decay-fractions", type=float, nargs="+", default=[0.7, 0.9])
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--lambda-d-adv", type=float, default=0.1)
    p.add_argument("--lambda-cls-adv", type=float, default=0.1)
    p.add_argument("--lambda-cosine", type=float, default=0.01)
    p.add_argument("--grl-weight", type=float, default=1.0)
    p.add_argument("--seed", type=int, choices=range(1, 6),
                   help="seed for both the data split and model initialization")
    p.add_argument("--split-seed", type=int, choices=range(1, 6),
                   help="alias for --seed")
    p.add_argument("--device", default=None)
    p.add_argument("--workers", type=int, default=0); p.add_argument("--output-dir", type=Path)
    args = _parse_with_config(p, {
        "input_length": ("data", "input_length"),
        "stride": ("data", "stride"),
        "cwru_samples_per_class_domain": ("data", "cwru", "samples_per_class_domain"),
        "cwru_source_train_fraction": ("data", "cwru", "source_train_fraction"),
        "hust_samples_per_class_domain": ("data", "hust", "samples_per_class_domain"),
        "hust_source_train_fraction": ("data", "hust", "source_train_fraction"),
        "batch_size": ("training", "batch_size_per_source"),
        "teacher_epochs": ("training", "teacher_epochs"),
        "epochs": ("training", "student_epochs"),
        "validation_interval_epochs": ("training", "validation_frequency_epochs"),
        "lr": ("training", "learning_rate"),
        "momentum": ("training", "momentum"),
        "weight_decay": ("training", "weight_decay"),
        "lr_decay_fractions": ("training", "manual_lr_decay_after_epochs"),
        "alpha": ("model_params", "alpha"),
        "beta": ("model_params", "beta"),
        "lambda_d_adv": ("model_params", "lambda_d_adv"),
        "lambda_cls_adv": ("model_params", "lambda_cls_adv"),
        "lambda_cosine": ("model_params", "lambda_cosine"),
        "grl_weight": ("model_params", "grl_weight"),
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
    torch.save(result, output / f"dis_split_seed_{args.split_seed}.pt")
    summary = {k: v for k, v in result.items() if k != "model_state_dict"}
    encoded = json.dumps(summary, ensure_ascii=False, indent=2,
                         allow_nan=False)
    (output / f"dis_split_seed_{args.split_seed}.json").write_text(encoded, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__": main()
