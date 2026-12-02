"""Run this model on the CWRU and HUST source/target tasks."""
import argparse
from itertools import combinations
from pathlib import Path

if __package__:
    from .train_Convformer_NSE_cwru import train_main as train_cwru, test_time as time_cwru
    from .train_Convformer_NSE_HUST import train_main as train_hust, test_time as time_hust
else:
    from train_Convformer_NSE_cwru import train_main as train_cwru, test_time as time_cwru
    from train_Convformer_NSE_HUST import train_main as train_hust, test_time as time_hust


SEEDS = (1, 2, 3, 4, 5)
DOMAINS = {"cwru": ("0", "1", "2", "3"),
           "hust": ("25Hz", "40Hz", "60Hz", "75Hz")}
DATASETS = {"cwru": "CWRU", "hust": "HUST"}
MODEL_DIR = Path(__file__).resolve().parent
DATA_DIR = MODEL_DIR.parents[1] / "data"


def main(argv=None):
    parser = argparse.ArgumentParser(description=MODEL_DIR.name)
    parser.add_argument("--dataset", required=True, choices=tuple(DOMAINS))
    parser.add_argument("--source", help="two comma-separated source domains; defaults to all six pairs")
    parser.add_argument("--seed", type=int, choices=SEEDS,
                        help="split and initialization seed; defaults to all five seeds")
    parser.add_argument("--snr", type=float, help="noise level in dB")
    parser.add_argument("--data-root", type=Path, help="directory containing the domains for this dataset")
    parser.add_argument("--output-dir", type=Path, default=MODEL_DIR / "outputs")
    parser.add_argument("--test-time", action="store_true", help="time inference with existing weights")
    args = parser.parse_args(argv)

    domains = DOMAINS[args.dataset]
    source_pairs = list(combinations(domains, 2))
    if args.source is not None:
        selected = [domain.strip() for domain in args.source.split(",")]
        source_pairs = [pair for pair in source_pairs if set(pair) == set(selected)]
        if len(selected) != 2 or not source_pairs:
            parser.error(f"--source must name two distinct domains from {', '.join(domains)}")

    data_root = args.data_root or DATA_DIR / DATASETS[args.dataset]
    variant = "clean" if args.snr is None else f"snr_{args.snr:g}"
    dataset_output = args.output_dir / args.dataset / variant
    train = train_cwru if args.dataset == "cwru" else train_hust
    time_inference = time_cwru if args.dataset == "cwru" else time_hust
    seeds = SEEDS if args.seed is None else (args.seed,)

    results = []
    for source in source_pairs:
        target = [domain for domain in domains if domain not in source]
        if args.dataset == "cwru":
            source_domains = [int(domain) for domain in source]
            target = [int(domain) for domain in target]
        else:
            source_domains = list(source)
        for seed in seeds:
            output = dataset_output / f"source_{'_'.join(source)}" / f"seed_{seed}"
            if args.test_time:
                value = time_inference(data_root, output, source_domains, target, seeds=seed, SINR=args.snr)
                (output / "test_time.txt").write_text(f"{value}\n", encoding="utf-8")
            else:
                accuracy = train(data_root, output, source_domains, target, seeds=seed, SINR=args.snr)
                results.append(f"{output.relative_to(dataset_output)}  {accuracy:.8f}\n")
    if results and args.seed is None:
        summary_dir = dataset_output if args.source is None else output.parent
        (summary_dir / "all_acc.txt").write_text("".join(results), encoding="utf-8")


if __name__ == "__main__":
    main()
