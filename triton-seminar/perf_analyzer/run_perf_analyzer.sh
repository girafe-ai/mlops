#!/usr/bin/env bash
set -euo pipefail

MEASUREMENT_INTERVAL_MS="${MEASUREMENT_INTERVAL_MS:-5000}"
STABILITY_PERCENTAGE="${STABILITY_PERCENTAGE:-10}"
MAX_TRIALS="${MAX_TRIALS:-10}"
PROTOCOL="${PROTOCOL:-http}"
analyzer=(docker compose run --rm perf-analyzer)
host=triton
default_range=1:8:1
if command -v perf_analyzer >/dev/null 2>&1; then
  analyzer=(perf_analyzer)
  host=localhost
  default_range=1
fi
CONCURRENCY_RANGE="${CONCURRENCY_RANGE:-$default_range}"
BATCH_SIZE="${BATCH_SIZE:-1}"
if [[ ! "$BATCH_SIZE" =~ ^[1-9][0-9]*$ ]]; then
  echo "BATCH_SIZE must be a positive integer" >&2
  exit 2
fi
SHARED_MEMORY_MODE="${SHARED_MEMORY_MODE:-none}"
shared_memory=(--shared-memory "$SHARED_MEMORY_MODE")
case "$SHARED_MEMORY_MODE" in
  none) ;;
  system|cuda) shared_memory+=(--output-shared-memory-size "$((BATCH_SIZE * 3 * 256 * 512 * 4))") ;;
  *) echo "SHARED_MEMORY_MODE must be none, system or cuda" >&2; exit 2 ;;
esac

case "$PROTOCOL" in
  http) port=8000 ;;
  grpc) port=8001 ;;
  *) echo "PROTOCOL must be http or grpc" >&2; exit 2 ;;
esac
URL="${URL:-$host:$port}"
RESULTS_DIR="${RESULTS_DIR:-perf_analyzer/results}"

mkdir -p "$RESULTS_DIR"
staging_dir="$(mktemp -d "$RESULTS_DIR/.perf-XXXXXX")"
trap 'rm -f -- "$staging_dir"/*.csv; rmdir -- "$staging_dir"' EXIT

missing_concurrency_levels() {
  # A zero end leaves the sweep unbounded. Perf Analyzer validates its own options.
  if [[ "$CONCURRENCY_RANGE" =~ ^([0-9]+)(:([0-9]+)(:([0-9]+))?)?$ ]]; then
    awk -F, -v first="${BASH_REMATCH[1]}" \
      -v last="${BASH_REMATCH[3]:-${BASH_REMATCH[1]}}" \
      -v step="${BASH_REMATCH[5]:-1}" '
      BEGIN {
        if (last == 0 || step == 0 || last < first) {
          skipped = 1
          exit
        }
      }
      NR == 1 {
        for (i = 1; i <= NF; i++) {
          gsub(/^[[:space:]\"]+|[[:space:]\"]+$/, "", $i)
          if ($i == "Concurrency") column = i
        }
        next
      }
      column {
        gsub(/^[[:space:]\"]+|[[:space:]\"]+$/, "", $column)
        if ($column ~ /^[0-9]+$/) seen[$column + 0] = 1
      }
      END {
        if (skipped) exit
        if (!column) {
          print "Concurrency column absent"
          exit
        }
        for (level = first + 0; level <= last; level += step) {
          if (!(level in seen)) {
            if (missing++) printf " "
            printf "%g", level
            if (missing == 10) {
              printf " ..."
              break
            }
          }
        }
        if (missing) printf "\n"
      }
    ' "$1"
  fi
}

for model_name in shapes shapes_dyn; do
  output="$staging_dir/${model_name}_perf.csv"
  printf 'Perf Analyzer model=%s\n' "$model_name"
  "${analyzer[@]}" \
    -m "$model_name" \
    -u "$URL" \
    -i "$PROTOCOL" \
    --async \
    --concurrency-range "$CONCURRENCY_RANGE" \
    --measurement-interval "$MEASUREMENT_INTERVAL_MS" \
    --stability-percentage "$STABILITY_PERCENTAGE" \
    --max-trials "$MAX_TRIALS" \
    --input-data random \
    --shape input:3,256,512 \
    -b "$BATCH_SIZE" \
    "${shared_memory[@]}" \
    -f "$output"
  if [[ ! -s "$output" ]] || [[ "$(wc -l < "$output")" -lt 2 ]]; then
    echo "Perf Analyzer produced no measurements for $model_name" >&2
    exit 1
  fi
  missing="$(missing_concurrency_levels "$output")"
  if [[ -n "$missing" ]]; then
    echo "Perf Analyzer incomplete for $model_name ($PROTOCOL). Missing levels: $missing" >&2
    exit 1
  fi
done

for model_name in shapes shapes_dyn; do
  mv -- "$staging_dir/${model_name}_perf.csv" "$RESULTS_DIR/"
done
