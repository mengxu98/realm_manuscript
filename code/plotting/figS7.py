import os
import math
import sys
import tempfile
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "functions"))

from pdf_assembly import PdfPanel, assemble_pdf_figure, layout_equal_height_row
from style import (
    BLUE_MAIN,
    GRAY_LIGHT,
    GRID,
    INK,
    MUTED,
    ORANGE,
    TEAL,
    TEAL_LIGHT,
    read_tsv,
    save_panel,
    setup_arial,
)


def build_figs7(res_root: Path, out_dir: Path) -> None:
    import pandas as pd
    uni = res_root / "unified_g5"
    pe = pd.read_table(uni / "part1_core_edges.tsv")
    cscc = pd.read_table(uni / "summary_tableS9_cscc.tsv")
    nc10 = ["Br5595", "Br8100", "HER2_A", "HER2_B", "HER2_C", "HER2_D", "HER2_E", "HER2_F", "HER2_G", "HER2_H"]
    piv = pe[pe["donor"].isin(nc10)].groupby(["donor", "sample", "method"])["auroc_e"].mean().groupby(["donor", "method"]).mean().unstack()
    rng = np.random.default_rng(7141)

    def _boot(other):
        d = (piv["REALM"] - piv[other]).to_numpy()
        bs = d[rng.integers(0, len(d), size=(20000, len(d)))].mean(axis=1)
        return float(d.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))

    with tempfile.TemporaryDirectory(prefix="realm_figS7_") as td:
        tmp = Path(td)

        fig, ax = plt.subplots(figsize=(3.75, 2.25))
        items = [
            ("vs Initial ($t$=0)", _boot("Initial"), BLUE_MAIN),
            ("vs Fixed-graph", _boot("Fixed_graph"), BLUE_MAIN),
            ("vs Fixed ($\\omega$=0.6, $\\lambda$=3.5)", _boot("Fixed_v1"), ORANGE),
            ("vs Uncoupled ($\\beta$=0)", _boot("Uncoupled"), TEAL),
            ("vs No group (edge+basis)", _boot("Edge_basis"), TEAL),
            ("vs Frozen $P^{(0)}$+affine", _boot("Frozen_P0"), TEAL),
            ("vs Centroid ($r$=0)", _boot("Centroid"), TEAL),
        ]
        yp = np.arange(len(items))[::-1]
        ax.axvline(0.0, color=MUTED, linestyle="--", linewidth=0.75, zorder=1)
        for idx, (lbl, (mval, lo, hi), col) in enumerate(items):
            ax.plot([lo, hi], [yp[idx], yp[idx]], color=col, linewidth=1.4, solid_capstyle="round", zorder=2)
            ax.scatter(mval, yp[idx], s=22, color=col, edgecolors="white", linewidths=0.55, zorder=3)
            ax.text(1.02, yp[idx], f"{mval:+.4f}", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=5.0, color=INK)
        ax.set_yticks(yp)
        ax.set_yticklabels([it[0] for it in items], fontsize=5.3)
        ax.set_ylim(-0.6, len(items) - 0.4)
        ax.set_xlim(-0.008, 0.132)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Paired $\\Delta$AUROC$_e$ (95% donor bootstrap CI)")
        ax.set_title("Mechanistic edge contrasts (10 non-cal.)", fontsize=6.5, pad=5)
        ax.grid(axis="x", linestyle="-", alpha=0.8)
        ax.grid(axis="y", linewidth=0.4, color=GRID)
        ax.set_axisbelow(True)
        p_a = save_panel(fig, tmp / "fs7a.pdf")

        fig, ax = plt.subplots(figsize=(3.85, 2.25))
        c_ord = ["REALM", "Initial", "PCA", "GraphPCA", "BANKSY_0.2", "BANKSY_0.8"]
        c_lbl = ["REALM", "Initial ($t$=0)", "PCA", "GraphPCA", "BANKSY 0.2", "BANKSY 0.8"]
        c_lut = {(r.protocol, r.method): float(r.marker_r2) for r in cscc.itertuples()}
        yc = np.arange(len(c_ord))[::-1]
        v_auto = [c_lut[("auto_leiden", m)] for m in c_ord]
        v_ml = [c_lut[("matched_leiden", m)] for m in c_ord]
        v_km = [c_lut[("matched_kmeans", m)] for m in c_ord]
        b_cols = [BLUE_MAIN if m == "REALM" else (TEAL_LIGHT if m == "Initial" else GRAY_LIGHT) for m in c_ord]
        ax.barh(yc, v_auto, height=0.54, color=b_cols, edgecolor="none", alpha=0.90, zorder=2, label="Leiden auto (bar)")
        ax.scatter(v_ml, yc + 0.11, s=22, color=TEAL, marker="D", edgecolors="white", linewidths=0.4, zorder=4, label="Leiden matched-K")
        ax.scatter(v_km, yc - 0.11, s=22, facecolors="white", edgecolors=INK, marker="s", linewidths=0.85, zorder=4, label="k-means matched-K")
        ax.set_yticks(yc)
        ax.set_yticklabels(c_lbl, fontsize=5.6)
        ax.get_yticklabels()[0].set_fontweight("bold")
        ax.get_yticklabels()[0].set_color(BLUE_MAIN)
        ax.set_xlim(0.0, 0.180)
        ax.set_ylim(-0.6, len(c_ord) - 0.4)
        ax.set_xlabel("Held-out marker $R^2$")
        ax.set_title("cSCC same-clusterer matched-K (4 patients)", fontsize=6.5, pad=6)
        ax.grid(axis="x", linestyle="-", alpha=0.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=3, fontsize=4.6, handlelength=0.85, handletextpad=0.30, columnspacing=0.85)
        p_b = save_panel(fig, tmp / "fs7b.pdf")

        h_r1, [(x_a, w_a), (x_b, w_b)] = layout_equal_height_row([p_a, p_b], x_left=5.5, x_right=180.5, gap_col=6.5)
        m_top, m_bot = 2.2, 2.0
        total_h = math.ceil(m_top + h_r1 + m_bot)
        y1 = total_h - m_top

        out_dir.mkdir(parents=True, exist_ok=True)
        assemble_pdf_figure(
            stem="figS7",
            page=(183.0, float(total_h)),
            panels=[
                PdfPanel("a", x_a, y1, w_a, p_a, label_x=x_a - 3.6, label_y=y1),
                PdfPanel("b", x_b, y1, w_b, p_b, label_x=x_b - 3.6, label_y=y1),
            ],
            out_dir=out_dir,
        )


def main() -> None:
    setup_arial()
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
    build_figs7(Path(os.environ.get("REALM_OUT_DIR", str(ROOT / "results"))), out_dir)


if __name__ == "__main__":
    main()
