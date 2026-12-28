#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

PYTHON_BIN="${PYTHON_BIN:-python3}"
OUT_ROOT="${REALM_OUT_DIR:-$(pwd)/results}"
UNI_DIR="$OUT_ROOT/unified_g5"

if [[ "${1:-}" == "--smoke" ]]; then
  "$PYTHON_BIN" code/benchmarks/summarize_unified_g5.py --smoke "$UNI_DIR" "$UNI_DIR"
else
  "$PYTHON_BIN" code/benchmarks/summarize_unified_g5.py "$UNI_DIR" "$UNI_DIR"
fi
