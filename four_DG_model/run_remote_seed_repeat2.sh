#!/usr/bin/env bash
set -u
# Optional scheduler only: each model owns its data, training and summary.
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)" || exit 1
RUN_ROOT="${RUN_ROOT:-$ROOT/training_runs/seeds_1_to_5_epochs_100}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-3}"
mkdir -p "$RUN_ROOT"

dispatch() {
  local model="$1" action="$2"
  case "$model" in
    DIS|DOGE_DARM|DOGE_Lifeisgood|SCRL) ;;
    *) echo "unknown model: $model" >&2; return 2 ;;
  esac
  RUN_ROOT="$RUN_ROOT" PYTHON_BIN="$PYTHON_BIN" MAX_ATTEMPTS="$MAX_ATTEMPTS" \
    bash "$ROOT/run_${model}_full.sh" "$action"
}

if [[ "${1:-}" == "summary" || "${1:-}" == "worker" ]]; then
  action="$1"
  shift
  if (( $# == 0 )); then
    echo "usage: $0 $action MODEL [MODEL ...]" >&2
    exit 2
  fi
  failed=0
  for model in "$@"; do
    if ! dispatch "$model" "$action"; then failed=1; fi
  done
  exit "$failed"
fi

MODELS=(DIS DOGE_DARM DOGE_Lifeisgood SCRL)

# GPU_IDS accepts a comma-separated physical GPU list, for example GPU_IDS=0,1.
# When it is omitted, preserve CUDA_VISIBLE_DEVICES if set; otherwise use GPU 0.
IFS=',' read -r -a GPU_POOL <<< "${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0}}"
if (( ${#GPU_POOL[@]} == 0 )); then
  GPU_POOL=(0)
fi

declare -a WORKER_PIDS=()
declare -a WORKER_MODELS=()
declare -a WORKER_LOGS=()
: > "$RUN_ROOT/worker_pids.tsv"

for index in "${!MODELS[@]}"; do
  model="${MODELS[$index]}"
  gpu="${GPU_POOL[$((index % ${#GPU_POOL[@]}))]}"
  mkdir -p "$RUN_ROOT/$model"
  log="$RUN_ROOT/$model/worker.log"
  CUDA_VISIBLE_DEVICES="$gpu" PYTHON_BIN="$PYTHON_BIN" RUN_ROOT="$RUN_ROOT" MAX_ATTEMPTS="$MAX_ATTEMPTS" bash "$ROOT/run_${model}_full.sh" worker > "$log" 2>&1 &
  pid=$!
  WORKER_PIDS+=("$pid")
  WORKER_MODELS+=("$model")
  WORKER_LOGS+=("$log")
  printf '%s\t%s\t%s\t%s\n' "$pid" "$model" "$gpu" "$log" >> "$RUN_ROOT/worker_pids.tsv"
  printf '[START] model=%s gpu=%s pid=%s log=%s\n' "$model" "$gpu" "$pid" "$log"
done

failed=0
for index in "${!WORKER_PIDS[@]}"; do
  pid="${WORKER_PIDS[$index]}"
  model="${WORKER_MODELS[$index]}"
  log="${WORKER_LOGS[$index]}"
  if wait "$pid"; then
    printf '[DONE] model=%s pid=%s\n' "$model" "$pid"
  else
    rc=$?
    failed=1
    printf '[WORKER-FAIL] model=%s pid=%s rc=%s log=%s\n' \
      "$model" "$pid" "$rc" "$log" >&2
  fi
done

printf 'Finished at %s; failed_workers=%s\n' "$(date -u +%FT%TZ)" "$failed"
exit "$failed"
