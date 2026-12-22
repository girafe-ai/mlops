#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
METRICS_FILE="${METRICS_FILE:-results/metrics.txt}"
URL="${URL:-localhost:8000}"
METRICS_URL="${METRICS_URL:-http://localhost:8002/metrics}"
NUM_REQUESTS="${NUM_REQUESTS:-200}"
read -r -a batch_sizes <<< "${CLIENT_BATCH_SIZES:-1 2 4 8}"
read -r -a concurrency_levels <<< "${CONCURRENCY_LEVELS:-1 2 4 8}"
status=0

mkdir -p "$(dirname "$METRICS_FILE")"

capture_metrics() {
  printf '\n--- %s ---\n' "$1" >> "$METRICS_FILE"
  if ! curl --fail --silent --show-error --max-time 5 "$METRICS_URL" >> "$METRICS_FILE"; then
    printf 'metrics unavailable\n' >> "$METRICS_FILE"
    status=1
  fi
}

run_profile() {
  local model_name="$1"
  local concurrency="$2"
  local batch_size="$3"

  printf '\nmodel=%s concurrency=%s batch_size=%s\n' \
    "$model_name" "$concurrency" "$batch_size" >> "$METRICS_FILE"
  capture_metrics before

  if ! "$PYTHON_BIN" "$SCRIPT_DIR/load_test_triton.py" \
    --url "$URL" \
    --model-name "$model_name" \
    --concurrency "$concurrency" \
    --batch-size "$batch_size" \
    --num-requests "$NUM_REQUESTS"; then
    printf 'profile failed\n' >> "$METRICS_FILE"
    status=1
  fi

  capture_metrics after
}

for batch_size in "${batch_sizes[@]}"; do
  for model_name in shapes shapes_dyn; do
    for concurrency in "${concurrency_levels[@]}"; do
      run_profile "$model_name" "$concurrency" "$batch_size"
    done
  done
done

exit "$status"
