#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
GPU_ROOT="${REALM_GPU_ROOT:-$PWD}"
export PYTHONPATH="${GPU_ROOT}/pylib_official:${GPU_ROOT}/pylib:${GPU_ROOT}/official_repos/STAGATE_pyG:${GPU_ROOT}/official_repos/SEDR:${PYTHONPATH:-}"
export LC_ALL=C PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY="${REALM_PYTHON:-python3}"
"$PY" -Bu run_gpu.py --method STAGATE --gpu 0 --workers 10 >stagate.log 2>&1 &
P1=$!
"$PY" -Bu run_gpu.py --method GraphST --gpu 1 --workers 10 >graphst.log 2>&1 &
P2=$!
"$PY" -Bu run_gpu.py --method SEDR --gpu 1 --workers 10 >sedr.log 2>&1 &
P3=$!
wait $P1
wait $P2
wait $P3
echo "ALL_3_GPU_METHODS_DONE"
