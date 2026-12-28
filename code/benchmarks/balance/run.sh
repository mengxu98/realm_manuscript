#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base="${REALM_ROOT:-$(cd ../../.. && pwd)}"
old="${REALM_REGION:-$base/code/benchmarks/region_recovery}"
final="${REALM_FINAL:-$base/code/benchmarks/final_validation}"
export PYTHONPATH="$final:$old:$base/code/functions:$base/code/methods"
export LC_ALL=C PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
case "$1" in
  history | external | prepare) test ! -e "$1.tsv" ;;
  *) exit 1 ;;
esac
"${REALM_PYTHON:-python3}" -Bu "$1.py"
