#!/usr/bin/env bash
# Run the complete seminar on one four-GPU node; keep logs and explicit status.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export MPLBACKEND=Agg
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
OUT="${1:-validation-run}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
if [[ -e "$OUT/status.tsv" ]]; then
  echo "Refusing to overwrite existing validation: $OUT" >&2
  exit 1
fi
run() {
  local name="$1"
  shift
  local code=0
  timeout --signal=TERM --kill-after=30s 600s "$@" >"$OUT/$name.log" 2>&1 || code=$?
  printf '%s\t%s\n' "$name" "$code" | tee -a "$OUT/status.tsv"
}
run environment python 00_setup/env_check.py
run schedules python -m unittest discover -s tests -v
run notebook jupyter nbconvert --to notebook --execute 00_setup/env_check.ipynb --output env_check.executed.ipynb --output-dir "$OUT" --ExecutePreprocessor.timeout=120
run schedule_afab python 04_pipeline_parallel/schedule_viz.py --stages 4 --microbatches 8 --schedule afab --out "$OUT/afab.png"
run schedule_1f1b python 04_pipeline_parallel/schedule_viz.py --stages 4 --microbatches 8 --schedule 1f1b --out "$OUT/1f1b.png"
run bubble python 04_pipeline_parallel/bubble_experiment.py
run baseline python 01_baseline/train.py
for n in 2 4; do
  run "tp_parity_$n" ./00_setup/launch.sh "$n" tests/check_tp.py
  run "ddp_$n" ./00_setup/launch.sh "$n" 02_data_parallel/train_ddp.py
  run "fsdp_$n" ./00_setup/launch.sh "$n" 02_data_parallel/train_fsdp.py
  run "tp_manual_$n" ./00_setup/launch.sh "$n" 03_tensor_parallel/train_tp_manual.py
  run "tp_dtensor_$n" ./00_setup/launch.sh "$n" 03_tensor_parallel/train_tp_dtensor.py
done
run pp_afab ./00_setup/launch.sh 2 04_pipeline_parallel/train_pp_afab.py
run pp_1f1b ./00_setup/launch.sh 2 04_pipeline_parallel/train_pp_1f1b.py
cp metrics.csv "$OUT/metrics.csv"
python - "$OUT/status.tsv" <<'PY'
import pathlib
import sys
rows = [line.split() for line in pathlib.Path(sys.argv[1]).read_text().splitlines()]
failed = [name for name, code in rows if code != '0']
print(f'{len(rows) - len(failed)}/{len(rows)} checks passed; failed: {failed}', flush=True)
sys.exit(bool(failed))
PY
