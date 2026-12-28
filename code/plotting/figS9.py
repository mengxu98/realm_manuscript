import math
import os
import sys
import tempfile
from pathlib import Path
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "functions"))

from thisplot import PdfPanel, assemble_pdf_figure, layout_equal_height_row
from style import (
    BLUE_LIGHT,
    BLUE_MAIN,
    GRAY_DARK,
    RED,
    TEAL,
    read_tsv,
    save_panel,
    setup_arial,
)


def build_fig_s8(res_root: Path, out_dir: Path) -> None:
    hp_rows = read_tsv(res_root / "audit_verification" / "summary_hard_prune.tsv")
    hp_real = [
        r
        for r in hp_rows
        if r["tier"] == "tier1_dev"
        and r["dataset"] in ("hbrc1_visium", "maynard_dlpfc")
    ]

    def mean_val(method: str, head: str, col: str = "macro") -> float:
        return float(
            np.mean(
                [
                    float(r[col])
                    for r in hp_real
                    if r["method"] == method and r["head"] == head
                ]
            )
        )

    methods = ["initial", "hard_prune", "full_adaptive"]
    labels = ["Initial\n($t$=0)", "Hard prune\n(70%)", "REALM\n(KL damped)"]
    x = np.arange(len(methods))
    halo = [pe.withStroke(linewidth=2.0, foreground="white")]

    with tempfile.TemporaryDirectory(prefix="realm_figs4_") as td:
        tmp = Path(td)

        # Panel a: Graph topology fragmentation & energy monotonicity
        fig, ax = plt.subplots(figsize=(3.10, 2.05))
        comps = [mean_val(m, "leiden_estimated_k", "n_comp_final") for m in methods]
        monos = [
            int(round(100.0 * mean_val(m, "leiden_estimated_k", "energy_monotone")))
            for m in methods
        ]
        cols_l = [GRAY_DARK, RED, BLUE_MAIN]
        ax.bar(x, comps, width=0.46, color=cols_l, edgecolor="none", zorder=3)
        ax.set_yscale("log")
        ax.set_ylim(0.5, 9500.0)
        ax.set_xlim(-0.55, 2.68)
        ax.set_yticks([1, 10, 100, 1000])
        ax.set_yticklabels(["1", "10", "100", "1000"], fontsize=5.8)
        ax.set_ylabel("Connected components", fontsize=6.4)
        ax.set_title("Graph topology (calibration tissues)", pad=6, fontsize=6.9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=5.8)
        ax.get_xticklabels()[2].set_fontweight("bold")
        ax.get_xticklabels()[2].set_color(BLUE_MAIN)
        ax.grid(axis="y", linestyle="-", alpha=0.8)
        ax.set_axisbelow(True)
        for xi, (cv, mv, bc) in enumerate(zip(comps, monos, cols_l)):
            top_y = cv * 1.48
            if xi == 0:
                txt = "1\n(ref)"
                tx = xi
            elif xi == 1:
                txt = f"{int(round(cv))}\n0% monotone"
                tx = xi
            else:
                txt = "1\n100% monotone"
                tx = xi + 0.06
            ax.text(
                tx,
                top_y,
                txt,
                ha="center",
                va="bottom",
                fontsize=5.3,
                color=bc,
                fontweight="bold" if xi > 0 else "normal",
                linespacing=1.18,
                path_effects=halo,
                zorder=5,
            )
        p_a = save_panel(fig, tmp / "fs8a.pdf")

        # Panel b: Clustering Macro-F1 across heads (same hard-prune benchmark)
        fig, ax = plt.subplots(figsize=(3.55, 2.05))
        heads = [
            ("leiden_estimated_k", "Auto Leiden", BLUE_MAIN),
            ("leiden_exact_k", "Target-$K$", BLUE_LIGHT),
            ("gmm_oracle_k", "GMM", TEAL),
        ]
        w = 0.24
        for hi, (hk, hlbl, hcol) in enumerate(heads):
            vals = [mean_val(m, hk, "macro") for m in methods]
            bars = ax.bar(
                x + (hi - 1) * w,
                vals,
                width=w,
                color=hcol,
                edgecolor="none",
                label=hlbl,
                zorder=3,
            )
            if hk == "leiden_exact_k":
                bars[1].set_edgecolor(RED)
                bars[1].set_linewidth(0.95)
                ax.text(
                    x[1],
                    vals[1] + 0.024,
                    f"{vals[1]:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=5.5,
                    color=RED,
                    fontweight="bold",
                    path_effects=halo,
                    zorder=6,
                )
                ax.text(
                    x[2],
                    vals[2] + 0.024,
                    f"{vals[2]:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=5.5,
                    color=BLUE_MAIN,
                    fontweight="bold",
                    path_effects=halo,
                    zorder=6,
                )
        ax.set_ylim(0.0, 0.65)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6])
        ax.tick_params(axis="y", labelsize=5.8)
        ax.set_ylabel("Macro-F1 (calibration mean)", fontsize=6.4)
        ax.set_title("Clustering outcome (calibration tissues)", pad=6, fontsize=6.9)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=5.8)
        ax.get_xticklabels()[2].set_fontweight("bold")
        ax.get_xticklabels()[2].set_color(BLUE_MAIN)
        ax.grid(axis="y", linestyle="-", alpha=0.8)
        ax.set_axisbelow(True)
        ax.legend(
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.50, -0.25),
            ncol=3,
            fontsize=5.5,
            handlelength=0.70,
            handleheight=0.60,
            columnspacing=0.58,
            handletextpad=0.22,
        )
        p_b = save_panel(fig, tmp / "fs8b.pdf")

        h1, [(xa, wa), (xb, wb)] = layout_equal_height_row(
            [p_a, p_b], x_left=6.0, x_right=176.0, gap_col=8.0
        )
        m_top, m_bot = 1.6, 1.4
        total_h = math.ceil(m_top + h1 + m_bot)
        y1 = total_h - m_top
        assemble_pdf_figure(
            stem="figS9",
            page=(182.0, float(total_h)),
            panels=[
                PdfPanel("a", xa, y1, wa, p_a, label_x=xa - 3.8, label_y=y1),
                PdfPanel("b", xb, y1, wb, p_b, label_x=xb - 3.8, label_y=y1),
            ],
            out_dir=out_dir,
        )


def main() -> None:
    setup_arial()
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
    build_fig_s8(Path(os.environ.get("REALM_OUT_DIR", str(ROOT / "results"))), out_dir)


if __name__ == "__main__":
    main()
