#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

PYTHON_BIN="${PYTHON_BIN:-python3}"
PYTHONPATH="$(pwd)/code/methods:$(pwd)/code/functions:$(pwd)/code/benchmarks:${PYTHONPATH:-}"
export PYTHONPATH

"$PYTHON_BIN" code/benchmarks/scrna_crossspecies/run_phase6_wholeslide_xenium_and_pbmc.py
"$PYTHON_BIN" code/benchmarks/wholeslide_scaling/benchmark_realm_speedup.py
