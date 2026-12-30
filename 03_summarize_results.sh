#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

PYTHON_BIN="${PYTHON_BIN:-python3}"
OUT_ROOT="${REALM_OUT_DIR:-$(pwd)/results}"
UNI_DIR="$OUT_ROOT/unified_g5"

if [[ "${1:-}" == "--smoke" ]]; then
  "$PYTHON_BIN" code/benchmarks/summarize_unified_g5.py --smoke "$UNI_DIR" "$UNI_DIR"
else
  if [[ $# -eq 0 && -e "$OUT_ROOT/g5_summary" ]]; then
    echo "The summary already exists. Supply --out NEW_DIR to rebuild in a separate directory." >&2
    exit 2
  fi
  "$PYTHON_BIN" code/benchmarks/summarize_tables.py "$OUT_ROOT" "$@"
fi
