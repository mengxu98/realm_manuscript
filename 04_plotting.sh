#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

PYTHON_BIN="${PYTHON_BIN:-python3}"
OUT_DIR="${1:-figures}"
mkdir -p "$OUT_DIR"

# Generates all computable main and supplementary publication figures (fig1-fig4, figS1-figS7, figS9, figS11).
"$PYTHON_BIN" code/plotting/fig1.py "$OUT_DIR"
"$PYTHON_BIN" code/plotting/fig2.py "$OUT_DIR"
"$PYTHON_BIN" code/plotting/fig3.py "$OUT_DIR"
"$PYTHON_BIN" code/plotting/fig4.py "$OUT_DIR"
"$PYTHON_BIN" code/plotting/figS1.py "$OUT_DIR"
"$PYTHON_BIN" code/plotting/figS2.py "$OUT_DIR"
"$PYTHON_BIN" code/plotting/figS3.py "$OUT_DIR"
"$PYTHON_BIN" code/plotting/figS4.py "$OUT_DIR"
"$PYTHON_BIN" code/plotting/figS5.py "$OUT_DIR"
"$PYTHON_BIN" code/plotting/figS6.py "$OUT_DIR"
"$PYTHON_BIN" code/plotting/figS7.py "$OUT_DIR"
REALM_FIG_OUT_DIR="$OUT_DIR" "$PYTHON_BIN" code/benchmarks/final_validation/figures.py scaling
"$PYTHON_BIN" code/benchmarks/structure/figure.py "$OUT_DIR"
