"""Sweep MDSCNet's cross-entropy and center-loss weights on noisy CWRU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
from itertools import product
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
from threading import Lock

CENTER_WEIGHTS = (0.0, 0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5)
CE_WEIGHTS = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5)
SEEDS = (1, 2, 3, 4, 5)
SOURCE = (0, 2)
TARGET = (1, 3)
SNR = -5


def make_jobs(center_weights=CENTER_WEIGHTS, ce_weights=CE_WEIGHTS):
    return [
        {"id": f"center_{center:g}/ce_{ce:g}/seed_{seed}",
         "center_weight": center, "ce_weight": ce, "seed": seed}
        for center, ce, seed in product(center_weights, ce_weights, SEEDS)
    ]


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_trial(data_root, output, job):
    if __package__:
        from .train_my_cwru_2 import train_main
    else:
        from train_my_cwru_2 import train_main

    print(json.dumps(job), flush=True)
    accuracy = float(train_main(
        data_root, output, list(SOURCE), list(TARGET), seeds=job["seed"],
        SINR=SNR, Ce=job["ce_weight"], Cin=job["center_weight"],
    ))
    if not math.isfinite(accuracy) or not 0 <= accuracy <= 1:
        raise ValueError(f"invalid target accuracy {accuracy}")
    if not (output / "best_model.pth").is_file():
        raise FileNotFoundError(output / "best_model.pth")
    write_json(output / "metrics.json", {**job, "target_accuracy": accuracy})


def write_tsv(path, rows, columns):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_sweep(data_root, output, jobs, workers):
    lock = Lock()
    active = {}
    finished = {}
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    manifest = {
        "dataset": "CWRU", "source": list(SOURCE), "target": list(TARGET),
        "snr_db": SNR, "jobs": jobs,
    }
    if manifest_path.is_file() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("output directory already contains a different experiment grid")
    write_json(manifest_path, manifest)
    center_weights = tuple(dict.fromkeys(job["center_weight"] for job in jobs))
    ce_weights = tuple(dict.fromkeys(job["ce_weight"] for job in jobs))
    weight_options = ["--center-weights", *map(str, center_weights),
                      "--ce-weights", *map(str, ce_weights)]
    env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8",
           "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "PYTHONDONTWRITEBYTECODE": "1"}

    def update_status():
        write_json(output / "status.json", {
            "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "state": "running" if len(finished) < len(jobs) else "finished",
            "total": len(jobs), "parallel_slots": workers, "running": len(active),
            "queued": len(jobs) - len(active) - len(finished),
            "succeeded": sum(row["status"] == "succeeded" for row in finished.values()),
            "failed": sum(row["status"] == "failed" for row in finished.values()),
            "active": list(active.values()),
        })

    def execute(item):
        index, job = item
        directory = output / "runs" / job["id"]
        directory.mkdir(parents=True, exist_ok=True)
        result_path = directory / "result.json"
        result = {**job, "status": "failed"}
        if result_path.is_file():
            previous = json.loads(result_path.read_text(encoding="utf-8"))
            if previous["status"] == "succeeded" and (output / previous["checkpoint"]).is_file():
                with lock:
                    finished[job["id"]] = previous
                    update_status()
                return

        for attempt in (1, 2):
            attempt_dir = directory / f"attempt_{attempt}"
            attempt_dir.mkdir(exist_ok=True)
            log = attempt_dir / "train.log"
            command = [sys.executable, "-u", str(Path(__file__).resolve()),
                       "--data-root", str(data_root), "--output-dir", str(attempt_dir),
                       "--trial-index", str(index), *weight_options]
            with log.open("w", encoding="utf-8") as stream:
                process = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
                with lock:
                    active[job["id"]] = {"id": job["id"], "pid": process.pid, "attempt": attempt,
                                         "log": str(log.relative_to(output))}
                    update_status()
                exit_code = process.wait()
            result.update(attempt=attempt, exit_code=exit_code, log=str(log.relative_to(output)))
            if exit_code == 0:
                metrics = json.loads((attempt_dir / "metrics.json").read_text(encoding="utf-8"))
                result.update(status="succeeded", target_accuracy=metrics["target_accuracy"],
                              checkpoint=str((attempt_dir / "best_model.pth").relative_to(output)))
                break

        write_json(result_path, result)
        with lock:
            active.pop(job["id"])
            finished[job["id"]] = result
            update_status()
        print(f"[{result['status'].upper()}] {job['id']} attempt={result['attempt']}", flush=True)

    update_status()
    print(f"[START] {len(jobs)} trials, {workers} parallel slots", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(execute, enumerate(jobs)):
            pass

    rows = [finished[job["id"]] for job in jobs]
    write_tsv(output / "per_seed.tsv", rows,
              ("center_weight", "ce_weight", "seed", "status", "target_accuracy", "checkpoint", "log"))
    summary = []
    for center, ce in product(center_weights, ce_weights):
        values = [row["target_accuracy"] for row in rows
                  if row["center_weight"] == center and row["ce_weight"] == ce
                  and row["status"] == "succeeded"]
        record = {"center_weight": center, "ce_weight": ce, "successful_seeds": len(values)}
        if len(values) == len(SEEDS):
            record.update(mean_target_accuracy=statistics.mean(values),
                          std_target_accuracy=statistics.pstdev(values))
        summary.append(record)
    write_tsv(output / "weight_summary.tsv", summary,
              ("center_weight", "ce_weight", "successful_seeds", "mean_target_accuracy", "std_target_accuracy"))
    print("[DONE] wrote per_seed.tsv and weight_summary.tsv", flush=True)
    return int(any(row["status"] == "failed" for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="directory containing CWRU domains 0–3")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--center-weights", type=float, nargs="+", default=CENTER_WEIGHTS)
    parser.add_argument("--ce-weights", type=float, nargs="+", default=CE_WEIGHTS)
    parser.add_argument("--plan", action="store_true", help="print the trial manifest")
    parser.add_argument("--trial-index", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    for name, weights in (("--center-weights", args.center_weights), ("--ce-weights", args.ce_weights)):
        if len(set(weights)) != len(weights) or any(not math.isfinite(w) or w < 0 for w in weights):
            parser.error(f"{name} must contain distinct, finite, nonnegative values")
    jobs = make_jobs(args.center_weights, args.ce_weights)
    if len({job["id"] for job in jobs}) != len(jobs):
        parser.error("weight values must produce distinct trial directory names")
    if args.plan:
        print(json.dumps(jobs, indent=2))
        return 0
    data_root = args.data_root.resolve()
    if any(not (data_root / str(domain)).is_dir() for domain in (*SOURCE, *TARGET)):
        parser.error("--data-root must contain CWRU domains 0, 1, 2 and 3")
    output = args.output_dir.resolve()
    if args.trial_index is not None:
        if not 0 <= args.trial_index < len(jobs):
            parser.error("invalid trial index")
        run_trial(data_root, output, jobs[args.trial_index])
        return 0
    return run_sweep(data_root, output, jobs, args.workers)


if __name__ == "__main__":
    sys.exit(main())

