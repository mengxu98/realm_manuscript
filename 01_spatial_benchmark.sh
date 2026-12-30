#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

PYTHON_BIN="${PYTHON_BIN:-python3}"
DATA_ROOT="${REALM_DATA_ROOT:-$(pwd)/data}"
OUT_ROOT="${REALM_OUT_DIR:-$(pwd)/results}"
case "${1:-}" in
  --check)
    exec "$PYTHON_BIN" code/benchmarks/summarize_tables.py "$OUT_ROOT" --check
    ;;
  --core)
    OUT_ROOT="${REALM_OUT_DIR:?Set REALM_OUT_DIR to a fresh core benchmark directory}"
    if [[ -e "$OUT_ROOT/unified_g5" ]]; then
      echo "Use a new core benchmark output directory" >&2
      exit 1
    fi
    ;;
  *)
    echo "Use --check for the frozen study or --core for a new core-only run. See README for full replay." >&2
    exit 2
    ;;
esac
RUN_PREPARE="${RUN_PREPARE:-auto}"
WORKERS="${REALM_WORKERS:-4}"
export REALM_DATA_ROOT="$DATA_ROOT"
export REALM_OUT_DIR="$OUT_ROOT"
export NUMBA_THREADING_LAYER="${NUMBA_THREADING_LAYER:-workqueue}"

"$PYTHON_BIN" code/benchmarks/check_environment.py \
  --data-root "$DATA_ROOT" \
  --out-root "$OUT_ROOT" \
  --require-realm

mkdir -p "$OUT_ROOT/unified_g5"

if [[ "$RUN_PREPARE" == "always" ]] || { [[ "$RUN_PREPARE" == "auto" ]] && [[ -z "$(find "$DATA_ROOT/processed" -maxdepth 2 -name '*.h5ad' 2>/dev/null || true)" ]]; }; then
  "$PYTHON_BIN" code/benchmarks/prepare_datasets.py --data-root "$DATA_ROOT"
fi

"$PYTHON_BIN" code/benchmarks/run_unified_g5.py \
  --data-root "$DATA_ROOT" \
  --out-dir "$OUT_ROOT/unified_g5" \
  --cores "$WORKERS"
