#!/usr/bin/env bash
set -u
# This model owns its complete task dispatch; no shared launcher is required.
MODEL="DOGE_Lifeisgood"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)" || exit 1
CODE="$ROOT/code"
RUN_ROOT="${RUN_ROOT:-$ROOT/training_runs/seeds_1_to_5_epochs_100}"
DATA_ROOT="${DATA_ROOT:-$ROOT/../data}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-3}"
GPU_ID="${GPU_ID:-0}"
SEEDS=(1 2 3 4 5)
TRIALS=(1)
declare -A ENTRY=([DOGE_Lifeisgood]="DOGE_Lifeisgood/train.py")
mkdir -p "$RUN_ROOT/$MODEL"
cd "$CODE" || exit 1
CWRU_TASKS=("C1:0,1:2,3" "C2:0,2:1,3" "C3:0,3:1,2" "C4:1,2:0,3" "C5:1,3:0,2" "C6:2,3:0,1")
HUST_TASKS=("H1:25Hz,40Hz:60Hz,75Hz" "H2:25Hz,60Hz:40Hz,75Hz" "H3:25Hz,75Hz:40Hz,60Hz" "H4:40Hz,60Hz:25Hz,75Hz" "H5:40Hz,75Hz:25Hz,60Hz" "H6:60Hz,75Hz:25Hz,40Hz")
NOISE_LEVELS=(10 5 0 -5)

run_once() {
  local model="$1" dataset="$2" task="$3" source="$4" target="$5" snr="$6" experiment_seed="$7" repeat="$8"
  local variant="clean"
  [[ -n "$snr" ]] && variant="snr_${snr}"
  local split_seed="$experiment_seed"
  local loader_workers=0
  [[ "$model" == "SCRL" ]] && loader_workers=32
  local run_dir="$RUN_ROOT/$model/$dataset/$task/$variant/seed_${experiment_seed}_repeat_${repeat}"
  local log="$run_dir/train.log"
  mkdir -p "$run_dir"
  [[ -f "$run_dir/status.seeded_100.ok" ]] && return 0

  local data_root="$DATA_ROOT/CWRU"
  [[ "$dataset" == "hust" ]] && data_root="$DATA_ROOT/HUST"
  local cmd=("$PYTHON_BIN" "${ENTRY[$model]}" --dataset "$dataset" --data-root "$data_root" --source "$source" --target "$target" --input-length 1024 --stride 1124 --seed "$experiment_seed" --device cuda --workers "$loader_workers" --output-dir "$run_dir")
  [[ "$model" == "SCRL" ]] && cmd+=(--repeats 1)
  [[ -n "$snr" ]] && cmd+=(--snr "$snr")

  printf '%q ' "${cmd[@]}" > "$run_dir/command.txt"; printf '\n' >> "$run_dir/command.txt"
  "$PYTHON_BIN" - "$run_dir/run_metadata.json" "$model" "$dataset" "$task" "$variant" "$source" "$target" "$experiment_seed" "$split_seed" "$repeat" <<'PY'
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
keys = (
    "model", "dataset", "task", "variant", "source_domains", "target_domains",
    "experiment_seed", "split_seed", "repeat",
)
values = list(sys.argv[2:])
metadata = dict(zip(keys, values))
for key in ("experiment_seed", "split_seed", "repeat"):
    metadata[key] = int(metadata[key])
metadata["training_seed"] = metadata["experiment_seed"]
path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
PY
  local attempt rc
  : > "$log"
  for ((attempt=1; attempt<=MAX_ATTEMPTS; attempt++)); do
    printf '[ATTEMPT %s/%s] %s\n' "$attempt" "$MAX_ATTEMPTS" "$(date -u +%FT%TZ)" >> "$log"
    # These two objectives exposed intermittent non-finite CUDA gradients
    # only while independent model workers shared one GPU.  Blocking
    # launches keeps each worker's kernel/error boundary deterministic while
    # preserving model-level concurrency.
    if [[ "$model" == "DGFDBenchmark" || "$model" == "SCRL" ]]; then
      CUDA_LAUNCH_BLOCKING="${DGF_SCRL_CUDA_LAUNCH_BLOCKING:-0}" \
        DISABLE_CUDNN="${DGF_SCRL_DISABLE_CUDNN:-0}" \
        stdbuf -oL -eL "${cmd[@]}" >> "$log" 2>&1
    else
      stdbuf -oL -eL "${cmd[@]}" >> "$log" 2>&1
    fi
    rc=$?
    if (( rc == 0 )); then
      rm -f "$run_dir/status.fail"
      printf '%s attempt=%s\n' "$(date -u +%FT%TZ)" "$attempt" > "$run_dir/status.seeded_100.ok"
      printf '[OK] %s/%s/%s/%s split_seed=%s repeat=%s training_seed=%s attempt=%s\n' "$model" "$dataset" "$task" "$variant" "$experiment_seed" "$repeat" "$experiment_seed" "$attempt"
      return 0
    fi
    printf '[RETRY] exit_code=%s\n' "$rc" >> "$log"
    rm -f "$run_dir"/*.pt
    find "$run_dir" -maxdepth 1 -type f -name '*.json' ! -name 'run_metadata.json' -delete
  done
  rm -f "$run_dir/status.seeded_100.ok"
  printf '%s exit_code=%s attempts=%s\n' "$(date -u +%FT%TZ)" "$rc" "$MAX_ATTEMPTS" > "$run_dir/status.fail"
  printf '[FAIL] %s/%s/%s/%s split_seed=%s repeat=%s training_seed=%s rc=%s attempts=%s\n' "$model" "$dataset" "$task" "$variant" "$experiment_seed" "$repeat" "$experiment_seed" "$rc" "$MAX_ATTEMPTS"
  return "$rc"
}

run_task() {
  local model="$1" dataset="$2" task="$3" source="$4" target="$5" snr="$6" experiment_seed repeat
  for experiment_seed in "${SEEDS[@]}"; do
    for repeat in "${TRIALS[@]}"; do
      run_once "$model" "$dataset" "$task" "$source" "$target" "$snr" "$experiment_seed" "$repeat"
    done
  done
}

build_summary() {
  local model="$1"
  "$PYTHON_BIN" - "$RUN_ROOT/$model" "${SEEDS[*]}" "${TRIALS[*]}" <<'PY'
import json, math, pathlib, statistics, sys
root = pathlib.Path(sys.argv[1])
seeds = [int(value) for value in sys.argv[2].split()]
repeats = [int(value) for value in sys.argv[3].split()]
expected_names = [f"seed_{seed}_repeat_{repeat}" for seed in seeds for repeat in repeats]
expected_count = len(expected_names)
group_specs = (
    [(dataset, f"{prefix}{index}", "clean")
     for dataset, prefix in (("cwru", "C"), ("hust", "H"))
     for index in range(1, 7)]
    + [("cwru", "C5", f"snr_{snr}") for snr in (10, 5, 0, -5)]
)
assert len(group_specs) == 16
rows = []
has_incomplete = False
for dataset, task, variant in group_specs:
    task_dir = root / dataset / task / variant
    values = []
    missing = []
    for name in expected_names:
        run_dir = task_dir / name
        result_files = [p for p in run_dir.glob('*.json') if p.name != 'run_metadata.json']
        if not (run_dir / 'status.seeded_100.ok').is_file():
            missing.append(f"{name}:no_status_ok")
            continue
        if len(result_files) != 1:
            missing.append(f"{name}:result_json_count={len(result_files)}")
            continue
        try:
            data = json.loads(result_files[0].read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as error:
            missing.append(f"{name}:invalid_result_json={type(error).__name__}")
            continue
        if data.get('seed') != int(name.split('_')[1]) or data.get('split_seed') != data.get('seed'):
            missing.append(f"{name}:seed_mismatch")
            continue
        value = data.get('target_test_accuracy', data.get('mean_target_accuracy'))
        if value is None:
            missing.append(f"{name}:missing_accuracy")
            continue
        try:
            value = float(value)
        except (TypeError, ValueError):
            missing.append(f"{name}:invalid_accuracy")
            continue
        if not math.isfinite(value):
            missing.append(f"{name}:non_finite_accuracy")
            continue
        values.append(value)
    successful_runs = len(values)
    complete = successful_runs == expected_count and not missing
    if not complete:
        has_incomplete = True
    mean_accuracy = statistics.mean(values) if values else ''
    variance_accuracy = statistics.pvariance(values) if values else ''
    std_accuracy = statistics.pstdev(values) if values else ''
    rows.append((
        dataset, task, variant, 'COMPLETE' if complete else 'INCOMPLETE',
        successful_runs, expected_count, mean_accuracy, variance_accuracy,
        std_accuracy, ';'.join(missing),
    ))
with (root / 'model_summary.tsv').open('w', encoding='utf-8') as handle:
    handle.write(
        'dataset\ttask\tvariant\tstatus\tsuccessful_runs\texpected_runs\t'
        'mean_accuracy\tvariance_accuracy\tstd_accuracy\tmissing_runs\n'
    )
    for row in rows:
        handle.write('\t'.join(map(str, row)) + '\n')
raise SystemExit(1 if has_incomplete else 0)
PY
}

run_model() {
  local model="$1" spec task source target snr
  mkdir -p "$RUN_ROOT/$model"
  cp "$CODE/$model/config.yaml" "$RUN_ROOT/$model/config.yaml"
  for spec in "${CWRU_TASKS[@]}"; do IFS=: read -r task source target <<< "$spec"; run_task "$model" cwru "$task" "$source" "$target" ""; done
  for spec in "${HUST_TASKS[@]}"; do IFS=: read -r task source target <<< "$spec"; run_task "$model" hust "$task" "$source" "$target" ""; done
  for snr in "${NOISE_LEVELS[@]}"; do run_task "$model" cwru C5 "1,3" "0,2" "$snr"; done
  build_summary "$model"
}

if [[ "${1:-}" == "summary" ]]; then
  build_summary "$MODEL"
  exit $?
fi
if [[ "${1:-}" == "worker" ]]; then
  run_model "$MODEL"
  exit $?
fi
SESSION="${SESSION_NAME:-dg_${MODEL,,}_seeded_100}"
LOG="$RUN_ROOT/$MODEL/launcher.log"
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session already exists: $SESSION" >&2
  exit 2
fi
SCRIPT="$ROOT/$(basename -- "${BASH_SOURCE[0]}")"
tmux new-session -d -s "$SESSION" \
  "CUDA_VISIBLE_DEVICES='$GPU_ID' PYTHON_BIN='$PYTHON_BIN' DATA_ROOT='$DATA_ROOT' RUN_ROOT='$RUN_ROOT' MAX_ATTEMPTS='$MAX_ATTEMPTS' bash '$SCRIPT' worker > '$LOG' 2>&1"
printf 'started model=%s session=%s gpu=%s run_root=%s log=%s\n' "$MODEL" "$SESSION" "$GPU_ID" "$RUN_ROOT" "$LOG"
