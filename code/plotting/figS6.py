import os
from collections import defaultdict
import math
import sys
import tempfile
from pathlib import Path
from typing import Dict, List
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "functions"))

from pdf_assembly import PdfPanel, assemble_pdf_figure, layout_equal_height_row
from style import (
    BLUE_MAIN,
    GRAY_DARK,
    GRAY_LIGHT,
    INK,
    MUTED,
    ORANGE,
    PURPLE,
    RED,
    TEAL,
    read_tsv,
    save_panel,
    setup_arial,
)


def build_fig_s6(res_root: Path, out_dir: Path) -> None:
    import pandas as pd
    uni_dir = res_root / "unified_g5"
    all_df = pd.read_table(uni_dir / "unified_26sections_all_methods_g5.tsv")
    s4_df = pd.read_table(uni_dir / "summary_tableS4_spatial.tsv")
    s5_df = pd.read_table(uni_dir / "summary_tableS5.tsv").set_index("method")
    scan_df = pd.read_table(uni_dir / "part2b_structure_scan_g5.tsv")

    with tempfile.TemporaryDirectory(prefix="realm_figs6_") as td:
        tmp = Path(td)

        # Panel a: Unified G5 heatmap across Xenium ROIs and Mouse Brain (K=52)
        xe = s4_df[s4_df["cohort"] == "XeniumROI"].set_index("method")
        mb = s4_df[s4_df["cohort"] == "MouseBrain"].set_index("method")
        m_ord = ["REALM", "BANKSY_0.2", "SEDR", "GraphPCA", "STAGATE", "GraphST", "CellCharter", "Tessera"]
        m_lbl = ["REALM", "BANKSY (0.2)", "SEDR", "GraphPCA", "STAGATE", "GraphST", "CellCharter", "Tessera"]
        raw_mat = np.array([
            [
                float(xe.loc[m, "auto_f1"]), float(xe.loc[m, "exact_f1"]), float(xe.loc[m, "exact_ari"]), float(xe.loc[m, "gmm_f1"]),
                float(mb.loc[m, "auto_f1"]), float(mb.loc[m, "exact_f1"]), float(mb.loc[m, "exact_ari"]), float(mb.loc[m, "km_f1"]),
            ]
            for m in m_ord
        ], dtype=float)
        col_min = raw_mat.min(axis=0)
        col_max = raw_mat.max(axis=0)
        norm_mat = (raw_mat - col_min) / np.maximum(col_max - col_min, 1e-9)
        hm_cmap = LinearSegmentedColormap.from_list("realm_hm", ["#F4F7FA", "#CEE0EE", "#5E97C2", "#1F5685"])

        fig, ax = plt.subplots(figsize=(4.45, 2.28))
        ax.imshow(norm_mat, aspect="auto", cmap=hm_cmap, vmin=0.0, vmax=1.0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        for i in range(raw_mat.shape[0]):
            for j in range(raw_mat.shape[1]):
                v = raw_mat[i, j]
                nv = norm_mat[i, j]
                is_best = abs(v - col_max[j]) < 1e-6
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=5.2, color="white" if nv > 0.62 else INK, fontweight="bold" if (is_best or i == 0) else "normal")
        for x_sep in np.arange(-0.5, raw_mat.shape[1], 1.0):
            ax.axvline(x_sep, color="white", linewidth=0.9 if abs(x_sep - 3.5) > 0.1 else 2.4)
        for y_sep in np.arange(-0.5, raw_mat.shape[0], 1.0):
            ax.axhline(y_sep, color="white", linewidth=0.9 if abs(y_sep - 0.5) > 0.1 else 1.8)
        ax.set_yticks(range(len(m_lbl)))
        ax.set_yticklabels(m_lbl, fontsize=5.8)
        ax.get_yticklabels()[0].set_fontweight("bold")
        ax.get_yticklabels()[0].set_color(BLUE_MAIN)
        ax.set_xticks(range(8))
        ax.set_xticklabels(["Auto\nF1", "Tgt-K\nF1", "Tgt-K\nARI", "GMM\nF1", "Auto\nF1", "Tgt-K\nF1", "Tgt-K\nARI", "k-means\nF1"], fontsize=5.15)
        ax.tick_params(length=0, pad=2.5)
        ax.text(1.5, -0.92, "Xenium ROIs (n = 10,762)", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=INK)
        ax.text(5.5, -0.92, "Mouse brain (K = 52)", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=INK)
        ax.plot([-0.42, 3.42], [-0.66, -0.66], color=INK, lw=0.75, clip_on=False)
        ax.plot([3.58, 7.42], [-0.66, -0.66], color=INK, lw=0.75, clip_on=False)
        ax.set_ylim(len(m_lbl) - 0.5, -0.5)
        p_a = save_panel(fig, tmp / "fs11a.pdf")

        # Panel b: Layered cortex (DLPFC non-cal + STARmap) vs discontinuous tumor (Xenium ROI + HBRC1), G5 exact+GMM
        coh_agg = (
            all_df.groupby(["cohort", "donor", "sample", "method", "protocol"])["macro"].mean()
            .groupby(["cohort", "donor", "method", "protocol"]).mean()
            .groupby(["cohort", "method", "protocol"]).mean()
        )
        fig, ax = plt.subplots(figsize=(3.15, 2.28))
        ax.fill_between([0.38, 0.52], [0.38, 0.52], [0.52, 0.52], color=BLUE_MAIN, alpha=0.045, zorder=0)
        pts = [
            ("REALM", "REALM", BLUE_MAIN, "o", 46, (-14, 7)),
            ("GraphPCA", "GraphPCA", TEAL, "D", 36, (-18, 7)),
            ("STAGATE", "STAGATE", ORANGE, "P", 40, (-16, 6)),
            ("CellCharter", "CellCharter", PURPLE, "s", 38, (-20, -11)),
            ("SEDR", "SEDR", GRAY_DARK, "^", 38, (6, -3)),
            ("GraphST", "GraphST", "#9B7663", "v", 38, (-34, -2)),
            ("BANKSY_0.2", "BANKSY (0.2)", RED, "X", 38, (-30, 8)),
            ("Tessera", "Tessera", "#8C564B", "h", 36, (-34, -7)),
        ]
        for m, lbl, col, mk, sz, off in pts:
            x_val = 0.25 * (
                float(coh_agg.loc[("STARmap", m, "exact_leiden")]) + float(coh_agg.loc[("STARmap", m, "gmm_oracle_k")]) +
                float(coh_agg.loc[("DLPFC_noncal", m, "exact_leiden")]) + float(coh_agg.loc[("DLPFC_noncal", m, "gmm_oracle_k")])
            )
            y_val = 0.25 * (
                float(coh_agg.loc[("XeniumROI", m, "exact_leiden")]) + float(coh_agg.loc[("XeniumROI", m, "gmm_oracle_k")]) +
                float(coh_agg.loc[("HBRC1", m, "exact_leiden")]) + float(coh_agg.loc[("HBRC1", m, "gmm_oracle_k")])
            )
            ax.scatter(x_val, y_val, c=col, marker=mk, s=sz, edgecolors="white", linewidths=0.5, zorder=4)
            ax.annotate(lbl, (x_val, y_val), xytext=off, textcoords="offset points", fontsize=5.6, color=BLUE_MAIN if m == "REALM" else INK, fontweight="bold" if m == "REALM" else "normal")
        ax.plot([0.36, 0.66], [0.36, 0.66], linestyle="--", color=MUTED, linewidth=0.75, zorder=1)
        ax.set_xlim(0.42, 0.66)
        ax.set_ylim(0.36, 0.55)
        ax.set_xlabel("Layered cortex Macro-F1", fontsize=6.2)
        ax.set_ylabel("Discontinuous tumor F1", fontsize=6.2)
        ax.set_title("Geometric regime boundary", pad=8, fontsize=6.7)
        ax.grid(True, linestyle="-", alpha=0.8)
        ax.set_axisbelow(True)
        p_b = save_panel(fig, tmp / "fs11b.pdf")

        # Panel c: HBRC1 (K=20) unified G5 module ablation + external comparators
        b_items = [
            ("REALM", "REALM", BLUE_MAIN, float(s5_df.loc["REALM", "HBRC1_Auto"]), float(s5_df.loc["REALM", "HBRC1_Exact"])),
            ("Centroid", "Centroid (r=0)", TEAL, float(s5_df.loc["Centroid", "HBRC1_Auto"]), float(s5_df.loc["Centroid", "HBRC1_Exact"])),
            ("Frozen_P0", "Frozen P(0)", TEAL, float(s5_df.loc["Frozen_P0", "HBRC1_Auto"]), float(s5_df.loc["Frozen_P0", "HBRC1_Exact"])),
            ("Edge_basis", "w/o groups", TEAL, float(s5_df.loc["Edge_basis", "HBRC1_Auto"]), float(s5_df.loc["Edge_basis", "HBRC1_Exact"])),
            ("Fixed_v1", "Fixed (0.6/3.5)", ORANGE, float(s5_df.loc["Fixed_v1", "HBRC1_Auto"]), float(s5_df.loc["Fixed_v1", "HBRC1_Exact"])),
            ("Initial", "Initial (t=0)", GRAY_DARK, float(s5_df.loc["Initial", "HBRC1_Auto"]), float(s5_df.loc["Initial", "HBRC1_Exact"])),
            ("GraphPCA", "GraphPCA", GRAY_LIGHT, float(coh_agg.loc[("HBRC1", "GraphPCA", "auto_leiden")]), float(coh_agg.loc[("HBRC1", "GraphPCA", "exact_leiden")])),
            ("STAGATE", "STAGATE", GRAY_LIGHT, float(coh_agg.loc[("HBRC1", "STAGATE", "auto_leiden")]), float(coh_agg.loc[("HBRC1", "STAGATE", "exact_leiden")])),
            ("CellCharter", "CellCharter", GRAY_LIGHT, float(coh_agg.loc[("HBRC1", "CellCharter", "auto_leiden")]), float(coh_agg.loc[("HBRC1", "CellCharter", "exact_leiden")])),
        ]
        fig, ax = plt.subplots(figsize=(3.55, 2.18))
        yb = np.arange(len(b_items))[::-1]
        au_vals = [x[3] for x in b_items]
        ex_vals = [x[4] for x in b_items]
        ax.barh(yb, au_vals, height=0.58, color=[x[2] for x in b_items], edgecolor="none", alpha=0.88, zorder=2, label="Auto Leiden")
        ax.scatter(ex_vals, yb, s=22, facecolors="white", edgecolors=INK, marker="D", linewidths=0.85, zorder=4, label="Target-K Leiden")
        ax.text(max(au_vals[0], ex_vals[0]) + 0.008, yb[0], f"{au_vals[0]:.3f}", va="center", ha="left", fontsize=5.4, color=BLUE_MAIN, fontweight="bold")
        ax.set_yticks(yb)
        ax.set_yticklabels([x[1] for x in b_items], fontsize=5.7)
        ax.get_yticklabels()[0].set_fontweight("bold")
        ax.get_yticklabels()[0].set_color(BLUE_MAIN)
        ax.set_xlim(0.0, 0.60)
        ax.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
        ax.set_ylim(-0.6, len(b_items) - 0.4)
        ax.set_xlabel("Macro-F1 (HBRC1, K=20)", fontsize=6.2)
        ax.set_title("Module ablation (HBRC1)", pad=6, fontsize=6.7)
        ax.grid(axis="x", linestyle="-", alpha=0.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2, fontsize=5.1, handlelength=0.85, handletextpad=0.35, columnspacing=0.65)
        p_c = save_panel(fig, tmp / "fs11c.pdf")

        # Panel d: Unified G5 resolution sweep on non-cal DLPFC (8 sections, 2 donors)
        dl_scan = scan_df[scan_df["cohort"] == "DLPFC_noncal"]
        sw = dl_scan.groupby(["donor", "sample", "method", "res"])[["k", "macro"]].mean().groupby(["donor", "method", "res"]).mean().groupby(["method", "res"]).mean()
        fig, ax = plt.subplots(figsize=(3.85, 2.18))
        curves = [
            ("REALM", "REALM", BLUE_MAIN, "o", "-"),
            ("Initial", "Initial ($t$=0)", GRAY_DARK, "^", "-"),
            ("GraphPCA", "GraphPCA", TEAL, "D", ":"),
            ("BANKSY_0.2", "BANKSY (0.2)", ORANGE, "s", "--"),
            ("CellCharter", "CellCharter", PURPLE, "v", "-."),
        ]
        for m, lbl, col, mk, ls in curves:
            sub = sw.loc[m].sort_index()
            ax.plot(sub["k"].to_numpy(), sub["macro"].to_numpy(), color=col, marker=mk, linestyle=ls, markersize=2.7, linewidth=1.2 if m == "REALM" else 1.05, label=lbl)
        ax.axvline(6.0, color=INK, linestyle=":", linewidth=0.75)
        ax.text(6.8, 0.14, "K=6", fontsize=5.7, color=INK)
        ax.set_xlim(1.0, 43.0)
        ax.set_ylim(0.10, 0.50)
        ax.set_xlabel("Pred. clusters $k$ (res 0.05–2.0)", fontsize=6.2)
        ax.set_ylabel("Macro-F1 (DLPFC non-cal.)", fontsize=6.2)
        ax.set_title("Resolution sweep (non-cal. DLPFC)", pad=6, fontsize=6.7)
        ax.grid(True, linestyle="-", alpha=0.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="lower right", fontsize=5.2, handlelength=1.1, labelspacing=0.18)
        p_d = save_panel(fig, tmp / "fs11d.pdf")

        h_r1, [(x_a, w_a), (x_b, w_b)] = layout_equal_height_row([p_a, p_b], x_left=5.5, x_right=180.5, gap_col=6.5)
        h_r2, [(x_c, w_c), (x_d, w_d)] = layout_equal_height_row([p_c, p_d], x_left=5.5, x_right=180.5, gap_col=6.5)
        m_top, m_bot, gap_row = 2.2, 2.0, 4.4
        total_h = math.ceil(m_top + h_r1 + gap_row + h_r2 + m_bot)
        y1 = total_h - m_top
        y2 = y1 - h_r1 - gap_row

        assemble_pdf_figure(
            stem="figS6",
            page=(183.0, float(total_h)),
            panels=[
                PdfPanel("a", x_a, y1, w_a, p_a, label_x=x_a - 3.6, label_y=y1),
                PdfPanel("b", x_b, y1, w_b, p_b, label_x=x_b - 3.6, label_y=y1),
                PdfPanel("c", x_c, y2, w_c, p_c, label_x=x_c - 3.6, label_y=y2),
                PdfPanel("d", x_d, y2, w_d, p_d, label_x=x_d - 3.6, label_y=y2),
            ],
            out_dir=out_dir,
        )


def main() -> None:
    setup_arial()
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
    build_fig_s6(Path(os.environ.get("REALM_OUT_DIR", str(ROOT / "results"))), out_dir)


if __name__ == "__main__":
    main()
