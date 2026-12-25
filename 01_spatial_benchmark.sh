#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

PYTHON_BIN="${PYTHON_BIN:-python3}"
DATA_ROOT="${REALM_DATA_ROOT:-$(pwd)/data}"
OUT_ROOT="${REALM_OUT_DIR:-$(pwd)/results}"
RUN_PHASE0="${RUN_PHASE0:-auto}"
WORKERS="${REALM_WORKERS:-4}"
export REALM_DATA_ROOT="$DATA_ROOT"
export REALM_OUT_DIR="$OUT_ROOT"
export NUMBA_THREADING_LAYER="${NUMBA_THREADING_LAYER:-workqueue}"

"$PYTHON_BIN" code/benchmarks/check_environment.py \
  --data-root "$DATA_ROOT" \
  --out-root "$OUT_ROOT" \
  --require-realm

mkdir -p "$OUT_ROOT/unified_g5"

if [[ "$RUN_PHASE0" == "always" ]] || { [[ "$RUN_PHASE0" == "auto" ]] && [[ -z "$(find "$DATA_ROOT/processed" -maxdepth 2 -name '*.h5ad' 2>/dev/null || true)" ]]; }; then
  "$PYTHON_BIN" code/benchmarks/spatial_tier1_tier2/prepare_phase0_data.py --data-root "$DATA_ROOT"
fi

"$PYTHON_BIN" code/benchmarks/run_unified_g5.py \
  --data-root "$DATA_ROOT" \
  --out-dir "$OUT_ROOT/unified_g5" \
  --cores "$WORKERS"
