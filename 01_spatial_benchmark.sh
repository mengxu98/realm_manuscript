#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

PYTHON_BIN="${PYTHON_BIN:-python3}"
DATA_ROOT="${REALM_DATA_ROOT:-$(pwd)/data}"
OUT_ROOT="${REALM_OUT_DIR:-$(pwd)/results}"
PYTHONPATH="$(pwd)/code/methods:$(pwd)/code/functions:$(pwd)/code/benchmarks:${PYTHONPATH:-}"
export PYTHONPATH

"$PYTHON_BIN" code/benchmarks/spatial_tier1_tier2/run_phase2_ablation.py \
  --dev-dir "$DATA_ROOT/processed/tier1_dev" \
  --ctrl-dir "$DATA_ROOT/processed/tier3_locked_test_and_controls" \
  --phase1-all-tsv "$OUT_ROOT/ablation_calibration/phase1_all_raw.tsv" \
  --out-dir "$OUT_ROOT/ablation_calibration"
"$PYTHON_BIN" code/benchmarks/spatial_tier1_tier2/run_phase35_calibrated_eval.py \
  --processed-root "$DATA_ROOT/processed" \
  --out-dir "$OUT_ROOT/ablation_calibration"
"$PYTHON_BIN" code/benchmarks/spatial_crossplatform/run_phase5_p0_strict_k_and_3factor.py
"$PYTHON_BIN" code/benchmarks/spatial_crossplatform/run_phase6_new_spatial_cpu.py
