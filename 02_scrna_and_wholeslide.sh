#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

PYTHON_BIN="${PYTHON_BIN:-python3}"
PYTHONPATH="$(pwd)/code/methods:$(pwd)/code/functions:$(pwd)/code/benchmarks:${PYTHONPATH:-}"
export PYTHONPATH

export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

case "${1:-}" in
  trajectory | blocked | whole)
    exec "$PYTHON_BIN" code/benchmarks/run_extensions.py "$@"
    ;;
  --legacy)
    : "${REALM_OUT_DIR:?Set REALM_OUT_DIR to a new directory for the earlier profiling workflow}"
    if [[ -e "$REALM_OUT_DIR" ]]; then
      echo "Use a new directory for historical comparisons." >&2
      exit 1
    fi
    echo "Historical PBMC and profiling controls only. These outputs are separate from the frozen benchmarks." >&2
    "$PYTHON_BIN" code/benchmarks/scrna_crossspecies/run_scrna_wholeslide.py
    "$PYTHON_BIN" code/benchmarks/wholeslide_scaling/run_isolated_profiling.py
    ;;
  *)
    echo "Usage: bash 02_scrna_and_wholeslide.sh {trajectory|blocked|whole} --processed DIR --out NEW_DIR [--sample SAMPLE] [--seed SEED] [--method METHOD]" >&2
    exit 2
    ;;
esac
