#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

PYTHON_BIN="${PYTHON_BIN:-python3}"
WORK_DIR="${1:-}"
if [[ -z "$WORK_DIR" ]]; then
  printf 'Usage: bash 00_small_sample.sh <clean_work_dir>\n' >&2
  printf 'Runs a clean-directory end-to-end smoke pipeline using official py-realm v0.4.0 on public 10x Visium HBRC1 + 1 synthetic control.\n' >&2
  exit 1
fi

if [[ -e "$WORK_DIR" && -n "$(ls -A "$WORK_DIR" 2>/dev/null || true)" ]]; then
  printf 'Work directory must be empty or non-existent: %s\n' "$WORK_DIR" >&2
  exit 1
fi

mkdir -p "$WORK_DIR/data" "$WORK_DIR/results/unified_g5" "$WORK_DIR/figures"
DATA_ROOT="$(cd "$WORK_DIR/data" && pwd)"
OUT_ROOT="$(cd "$WORK_DIR/results" && pwd)"
FIG_ROOT="$(cd "$WORK_DIR/figures" && pwd)"
export REALM_DATA_ROOT="$DATA_ROOT"
export REALM_OUT_DIR="$OUT_ROOT"
export NUMBA_THREADING_LAYER="${NUMBA_THREADING_LAYER:-workqueue}"

printf '[1/5] Preflight check (requiring official py-realm)\n'
"$PYTHON_BIN" code/benchmarks/check_environment.py \
  --data-root "$DATA_ROOT" \
  --out-root "$OUT_ROOT" \
  --require-realm

printf '[2/5] Download, verify and preprocess public HBRC1 Visium + synthetic control\n'
"$PYTHON_BIN" code/benchmarks/spatial_tier1_tier2/prepare_phase0_data.py \
  --data-root "$DATA_ROOT" \
  --only small_sample

printf '[3/5] Run official py-realm v0.4.0 + controls under shared UMAP fuzzy 15-NN (G5)\n'
"$PYTHON_BIN" code/benchmarks/run_unified_g5.py \
  --data-root "$DATA_ROOT" \
  --out-dir "$OUT_ROOT/unified_g5" \
  --seeds 11 \
  --smoke

printf '[4/5] Summarize clean-directory unified_g5 outputs (reading REALM_OUT_DIR only)\n'
bash 03_summarize_results.sh --smoke

printf '[5/5] Plot small-sample unified_g5 summary\n'
"$PYTHON_BIN" - "$OUT_ROOT/unified_g5/summary_smoke.tsv" "$FIG_ROOT" <<'PY'
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import thisplot as tp

summary_tsv = Path(sys.argv[1])
fig_dir = Path(sys.argv[2])
df = pd.read_table(summary_tsv)
sub = df[(df["cohort"] == "HBRC1") & (df["protocol"] == "auto_leiden")].sort_values("macro", ascending=True)
if sub.empty:
    raise SystemExit("No HBRC1 auto_leiden rows found in summary_smoke.tsv")

tp.configure_style(base_size=7.2, palette="slate")
fig, ax = plt.subplots(figsize=(5.2, 3.2))
cols = [tp.palette_colors(2, palette="Chinese")[0] if m == "REALM" else "#7b8a97" for m in sub["method"]]
ax.barh(sub["method"], sub["macro"], color=cols, height=0.58)
ax.set_xlabel("Auto-Leiden Macro-F1 (HBRC1, UMAP 15-NN, seed 11)")
tp.theme_capped(ax, x_cont=True, y_cont=False, hide_y=True, grid="x")
fig.tight_layout()
tp.save_figure(fig, fig_dir / "small_sample_hbrc1_summary", formats=("pdf", "png"), dpi=300, close=True)
print("Wrote:", fig_dir / "small_sample_hbrc1_summary.pdf")
PY

printf 'Small-sample official py-realm v0.4.0 end-to-end pipeline verified in %s\n' "$WORK_DIR"
printf 'Note: This single-sample workflow check validates clean-directory execution without replacing full multi-cohort archives.\n'
