#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export LC_ALL=C OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4 NUMEXPR_NUM_THREADS=1
base="${REALM_ROOT:-$(cd ../../.. && pwd)}"
if ! test -e observed.py; then
  patch -o observed.py "$base/code/methods/realm/realm_fast.py" <history.patch
fi
python3 -Bu capture.py
