#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base="${REALM_ROOT:-$(cd ../../.. && pwd)}"
export REALM_ROOT="$base"
py="${REALM_PYTHON:-python3}"
previous="${REALM_REGION:-$base/code/benchmarks/region_recovery}"
test ! -e out
test -d "$previous/confirm/cache"
test "$(find "$previous/confirm/cache" -name '*.npz' | wc -l)" -eq 105
export PYTHONPATH="$base/code/functions:$base/code/methods:$previous"
export PYTHONDONTWRITEBYTECODE=1 LC_ALL=C NUMEXPR_NUM_THREADS=1
mkdir out logs refs
run_task() {
  local label="$1"
  local threads="$2"
  shift 2
  OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" "$py" -Bu "$@" >"logs/$label.log" 2>&1
}
run_task prepare 4 make_variant.py
run_task verify 4 verify.py
run_task development 4 optimize.py
run_task selection 4 select_model.py
run_task benchmark 4 benchmark.py
run_task endpoints 4 endpoints.py
run_task stability 2 stability.py
run_task corrections 8 reexport.py
run_task controls 2 controls.py
run_task biology 2 biology.py
run_task guard 2 guard.py
run_task cells 4 extension.py cells
run_task whole1 8 whole.py 1
run_task whole2 8 whole.py 2
run_task fetch 2 fetch.py
run_task pathology 2 extension.py crc
run_task colon 8 colon.py
run_task maps 2 maps.py
