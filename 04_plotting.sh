#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODE="all"
if [[ "${1:-}" == "--archived" || "${1:-}" == "--all" ]]; then
  MODE="${1#--}"
  shift
fi
OUT_DIR="${1:-figures}"
RESULTS_ROOT="${REALM_OUT_DIR:-$(pwd)/results}"
export REALM_OUT_DIR="$RESULTS_ROOT"
mkdir -p "$OUT_DIR"

HIST_DIR="$RESULTS_ROOT/mechanism_biology/histology"
if [[ "$MODE" == "all" && ! -d "$HIST_DIR" ]]; then
  printf 'Missing excluded histology assets in %s (needed by fig2, fig4, figS1, figS3).\n' "$HIST_DIR" >&2
  printf 'Run "bash 04_plotting.sh --archived %s" to rebuild all figures computable from archived tables alone.\n' "$OUT_DIR" >&2
  exit 1
fi

"$PYTHON_BIN" code/plotting/fig3.py "$OUT_DIR"
"$PYTHON_BIN" code/plotting/figS2.py "$OUT_DIR"
"$PYTHON_BIN" code/plotting/figS4.py "$OUT_DIR"
"$PYTHON_BIN" code/plotting/figS5.py "$OUT_DIR"
"$PYTHON_BIN" code/plotting/figS6.py "$OUT_DIR"
"$PYTHON_BIN" code/plotting/figS7.py "$OUT_DIR"
"$PYTHON_BIN" code/plotting/figS8.py "$OUT_DIR"
"$PYTHON_BIN" code/plotting/figS9.py "$OUT_DIR"

if [[ "$MODE" == "all" ]]; then
  "$PYTHON_BIN" code/plotting/fig2.py "$OUT_DIR"
  "$PYTHON_BIN" code/plotting/fig4.py "$OUT_DIR"
  "$PYTHON_BIN" code/plotting/figS1.py "$OUT_DIR"
  "$PYTHON_BIN" code/plotting/figS3.py "$OUT_DIR"
fi
