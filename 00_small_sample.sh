#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

PYTHON_BIN="${PYTHON_BIN:-python3}"
WORK_DIR="${1:-}"
if [[ -z "$WORK_DIR" ]]; then
  printf 'Usage: bash 00_small_sample.sh <clean_work_dir>\n' >&2
  printf 'Runs a clean-directory end-to-end smoke pipeline on public 10x Visium HBRC1 + 1 synthetic control.\n' >&2
  exit 1
fi

if [[ -e "$WORK_DIR" && -n "$(ls -A "$WORK_DIR" 2>/dev/null || true)" ]]; then
  printf 'Work directory must be empty or non-existent: %s\n' "$WORK_DIR" >&2
  exit 1
fi

mkdir -p "$WORK_DIR/data" "$WORK_DIR/results/ablation_calibration" "$WORK_DIR/figures"
DATA_ROOT="$(cd "$WORK_DIR/data" && pwd)"
OUT_ROOT="$(cd "$WORK_DIR/results" && pwd)"
FIG_ROOT="$(cd "$WORK_DIR/figures" && pwd)"
PYTHONPATH="$(pwd)/code/methods:$(pwd)/code/functions:$(pwd)/code/benchmarks:${PYTHONPATH:-}"
export PYTHONPATH

printf '[1/5] Preflight check\n'
"$PYTHON_BIN" code/benchmarks/check_environment.py \
  --data-root "$DATA_ROOT" \
  --out-root "$OUT_ROOT"

printf '[2/5] Download, verify and preprocess public HBRC1 Visium + synthetic control\n'
"$PYTHON_BIN" code/benchmarks/spatial_tier1_tier2/prepare_phase0_data.py \
  --data-root "$DATA_ROOT" \
  --only small_sample

printf '[3/5] Phase 1 CPU baselines -> phase1_all_raw.tsv\n'
"$PYTHON_BIN" code/benchmarks/spatial_tier1_tier2/run_phase1_baselines.py \
  --data-dir "$DATA_ROOT/processed/tier1_dev" \
  --out-dir "$OUT_ROOT/ablation_calibration" \
  --suite cpu \
  --seeds 11 \
  --workers 1
"$PYTHON_BIN" code/benchmarks/spatial_tier1_tier2/summarize_phase1.py \
  --cpu-tsv "$OUT_ROOT/ablation_calibration/phase1_cpu_raw_metrics.tsv" \
  --diag-tsv "$OUT_ROOT/ablation_calibration/phase1_openloop_graph_diagnostics.tsv" \
  --out-dir "$OUT_ROOT/ablation_calibration"

printf '[4/5] Phase 2 REALM ablation on HBRC1 + synthetic control\n'
"$PYTHON_BIN" code/benchmarks/spatial_tier1_tier2/run_phase2_ablation.py \
  --dev-dir "$DATA_ROOT/processed/tier1_dev" \
  --ctrl-dir "$DATA_ROOT/processed/tier3_locked_test_and_controls" \
  --phase1-all-tsv "$OUT_ROOT/ablation_calibration/phase1_all_raw.tsv" \
  --out-dir "$OUT_ROOT/ablation_calibration" \
  --seeds 11 \
  --workers 1

printf '[5/5] Summarize and plot small-sample workflow output\n'
"$PYTHON_BIN" - "$OUT_ROOT/ablation_calibration" "$FIG_ROOT" <<'PY'
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import thisplot as tp

res_dir = Path(sys.argv[1])
fig_dir = Path(sys.argv[2])
p1 = pd.read_table(res_dir / "phase1_all_raw.tsv")
p2 = pd.read_table(res_dir / "phase2_ablation_raw.tsv")
both = pd.concat([p1, p2], ignore_index=True)
sub = both[(both["dataset"] == "hbrc1_visium") & (both["clustering_head"] == "leiden_estimated_k")]
summary = (
    sub.groupby("method", as_index=False)[["macro_f1", "ari", "thin_domain_mean_f1", "embed_wall_seconds"]]
    .mean()
    .sort_values("macro_f1", ascending=True)
)
summary.to_csv(res_dir / "small_sample_hbrc1_summary.tsv", sep="\t", index=False)

tp.configure_style(base_size=7.2, palette="slate")
fig, ax = plt.subplots(figsize=(5.6, 3.8))
cols = [tp.palette_colors(2, palette="Chinese")[0] if m.startswith("A4_") else "#7b8a97" for m in summary["method"]]
ax.barh(summary["method"], summary["macro_f1"], color=cols, height=0.62)
ax.set_xlabel("Auto-Leiden Macro-F1 (HBRC1, seed 11)")
tp.theme_capped(ax, x_cont=True, y_cont=False, hide_y=True, grid="x")
fig.tight_layout()
tp.save_figure(fig, fig_dir / "small_sample_hbrc1_summary", formats=("pdf", "png"), dpi=300, close=True)
print("Wrote:", res_dir / "small_sample_hbrc1_summary.tsv")
print("Wrote:", fig_dir / "small_sample_hbrc1_summary.pdf")
PY

printf 'Small-sample end-to-end pipeline verified in %s\n' "$WORK_DIR"
printf 'Note: This single-sample workflow check does not replace full multi-cohort recomputation.\n'
