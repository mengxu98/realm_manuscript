#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base="${REALM_ROOT:-$(cd ../../.. && pwd)}"
old="${REALM_REGION:-$base/code/benchmarks/region_recovery}"
final="${REALM_FINAL:-$base/code/benchmarks/final_validation}"
sens="${REALM_SENS:-$base/code/benchmarks/sensitivity_mechanistic}"
export PYTHONPATH=".:$sens:$final:$old:$base/code/functions:$base/code/methods"
export LC_ALL=C PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY="${REALM_PYTHON:-python3}"
"$PY" -Bu run_graphs.py
