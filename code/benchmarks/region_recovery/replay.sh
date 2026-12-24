#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base="${REALM_ROOT:-$(cd ../../.. && pwd)}"
py="${REALM_PYTHON:-python3}"
export LC_ALL=C PYTHONPATH="$base/code/functions:$base/code/methods"
export NUMEXPR_NUM_THREADS=1 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir confirm
mkdir confirm/readouts
cp observed.py capture.py score.py summarize.py primary_manifest.tsv tier2_ext_her2st_manifest.tsv confirm/
(
  cd confirm
  "$py" -Bu capture.py
  "$py" -Bu - <<'PY'
from concurrent.futures import ProcessPoolExecutor
import score
score.test()
jobs=sorted((score.root/"cache").glob("*.npz"))
assert len(jobs)==105
(score.root/"scores").mkdir()
with ProcessPoolExecutor(5) as pool:
    list(pool.map(score.score_file,jobs))
PY
  "$py" -Bu summarize.py
  test "$(wc -l <readouts/mismatches.tsv)" -eq 1
)
patch -o gated.py "$base/code/methods/realm/realm_fast.py" <gate.patch
"$py" -Bu pilot.py
"$py" -Bu boundary.py
"$py" -Bu local_scan.py
"$py" -Bu matched.py
patch -o fixed.py "$base/code/methods/realm/realm_fast.py" <fixed.patch
"$py" -Bu mechanism.py
"$py" -Bu screen.py
"$py" -Bu consensus.py
"$py" -Bu persistence.py
