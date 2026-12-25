#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

PYTHON_BIN="${PYTHON_BIN:-python3}"
DATA_ROOT="${REALM_DATA_ROOT:-$(pwd)/data}"
OUT_ROOT="${REALM_OUT_DIR:-$(pwd)/results}"
RUN_PHASE0="${RUN_PHASE0:-auto}"
RUN_PHASE1="${RUN_PHASE1:-auto}"
WORKERS="${REALM_WORKERS:-4}"
PYTHONPATH="$(pwd)/code/methods:$(pwd)/code/functions:$(pwd)/code/benchmarks:${PYTHONPATH:-}"
export PYTHONPATH
export REALM_DATA_ROOT="$DATA_ROOT"
export REALM_OUT_DIR="$OUT_ROOT"

"$PYTHON_BIN" code/benchmarks/check_environment.py \
  --data-root "$DATA_ROOT" \
  --out-root "$OUT_ROOT"

mkdir -p "$OUT_ROOT/ablation_calibration"

if [[ "$RUN_PHASE0" == "always" ]] || { [[ "$RUN_PHASE0" == "auto" ]] && [[ -z "$(find "$DATA_ROOT/processed/tier1_dev" -maxdepth 1 -name '*.h5ad' 2>/dev/null || true)" ]]; }; then
  "$PYTHON_BIN" code/benchmarks/spatial_tier1_tier2/prepare_phase0_data.py --data-root "$DATA_ROOT"
fi

PHASE1_TSV="$OUT_ROOT/ablation_calibration/phase1_all_raw.tsv"
if [[ "$RUN_PHASE1" == "always" ]] || { [[ "$RUN_PHASE1" == "auto" ]] && [[ ! -f "$PHASE1_TSV" ]]; }; then
  "$PYTHON_BIN" code/benchmarks/spatial_tier1_tier2/run_phase1_baselines.py \
    --data-dir "$DATA_ROOT/processed/tier1_dev" \
    --out-dir "$OUT_ROOT/ablation_calibration" \
    --suite cpu \
    --workers "$WORKERS"
  "$PYTHON_BIN" code/benchmarks/spatial_tier1_tier2/summarize_phase1.py \
    --cpu-tsv "$OUT_ROOT/ablation_calibration/phase1_cpu_raw_metrics.tsv" \
    --diag-tsv "$OUT_ROOT/ablation_calibration/phase1_openloop_graph_diagnostics.tsv" \
    --out-dir "$OUT_ROOT/ablation_calibration"
fi

"$PYTHON_BIN" code/benchmarks/spatial_tier1_tier2/run_phase2_ablation.py \
  --dev-dir "$DATA_ROOT/processed/tier1_dev" \
  --ctrl-dir "$DATA_ROOT/processed/tier3_locked_test_and_controls" \
  --phase1-all-tsv "$PHASE1_TSV" \
  --out-dir "$OUT_ROOT/ablation_calibration" \
  --workers "$WORKERS"
"$PYTHON_BIN" code/benchmarks/spatial_tier1_tier2/run_phase35_calibrated_eval.py \
  --processed-root "$DATA_ROOT/processed" \
  --out-dir "$OUT_ROOT/ablation_calibration" \
  --workers "$WORKERS"
"$PYTHON_BIN" code/benchmarks/spatial_crossplatform/run_phase5_p0_strict_k_and_3factor.py
"$PYTHON_BIN" code/benchmarks/spatial_crossplatform/run_phase6_new_spatial_cpu.py
