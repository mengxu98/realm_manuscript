import os
import math
import sys
import tempfile
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "functions"))

from thisplot import PdfPanel, assemble_pdf_figure, measure_aspect
from style import (
    BLUE_MAIN,
    COHORT_COLORS,
    GRAY_DARK,
    GRID,
    INK,
    MUTED,
    NAVY,
    ORANGE,
    TEAL,
    save_panel,
    setup_arial,
)


def build_sensitivity_fig(res_root: Path, out_dir: Path) -> None:
    setup_arial()
    df = pd.read_table(res_root / "unified_g5" / "summary_tableS2.tsv").set_index("cfg")
    params = [
        ("lam", "$\\lambda$", "0.5x", "auto", "2.0x", "lam_0.5x", "lam_2.0x"),
        ("gamma", "$\\gamma$", "0.075", "0.15", "0.30", "gamma_0.5x", "gamma_2.0x"),
        ("beta", "$\\beta$", "0.25", "0.5", "1.0", "beta_0.5x", "beta_2.0x"),
        (
            "eta_e",
            "$\\tilde{\\eta}_e$",
            "1.5",
            "3.0",
            "6.0",
            "eta_e_0.5x",
            "eta_e_2.0x",
        ),
        (
            "eta_s",
            "$\\tilde{\\eta}_s$",
            "2.5",
            "5.0",
            "10.0",
            "eta_s_0.5x",
            "eta_s_2.0x",
        ),
        ("omega", "$\\omega$", "0.4", "auto", "0.8", "omega_0.4", "omega_0.8"),
    ]
    cohorts = [
        ("HER2st_8", "HER2st (8 patients)", COHORT_COLORS["HER2st"], "o", "-"),
        ("DLPFC_8", "DLPFC non-cal. (8)", COHORT_COLORS["DLPFC_noncal"], "s", "-"),
        ("DLPFC_12", "DLPFC all (12)", COHORT_COLORS["DLPFC_all"], "^", "--"),
        ("HBRC1", "HBRC1 ($K$=20)", COHORT_COLORS["HBRC1"], "D", ":"),
    ]

    with tempfile.TemporaryDirectory(prefix="realm_sens_") as td:
        tmp = Path(td)
        fig, axes = plt.subplots(
            6, 3, figsize=(7.05, 5.85), gridspec_kw={"wspace": 0.24, "hspace": 0.42}
        )
        col_titles = [
            "Expr. edge $\\Delta$AUROC vs init.",
            "Expr. edge AUROC (final)",
            "Cross-class edge share $C_e$ (%)",
        ]
        xs = np.array([0, 1, 2])
        r_def = df.loc["default"]
        for r_idx, (_, plbl, v_lo, v_def, v_hi, k_lo, k_hi) in enumerate(params):
            r_lo = df.loc[k_lo]
            r_hi = df.loc[k_hi]
            for c_idx in range(3):
                ax = axes[r_idx, c_idx]
                if c_idx == 0:
                    ax.axhline(0.0, color=MUTED, lw=0.65, ls=":", zorder=1)
                ax.axvline(1.0, color=GRID, lw=0.9, zorder=0)
                for ctag, clbl, col, mk, ls in cohorts:
                    suf = ["_dauc", "_auroc", "_ce"][c_idx]
                    ys = [
                        float(r_lo[ctag + suf]),
                        float(r_def[ctag + suf]),
                        float(r_hi[ctag + suf]),
                    ]
                    ax.plot(
                        xs,
                        ys,
                        color=col,
                        ls=ls,
                        marker=mk,
                        ms=3.2,
                        mfc=col,
                        mec="white",
                        mew=0.4,
                        lw=1.15,
                        label=clbl if (r_idx == 0 and c_idx == 0) else None,
                        zorder=3,
                    )
                ax.set_xticks(xs)
                ax.set_xticklabels([v_lo, v_def, v_hi], fontsize=5.3)
                ax.get_xticklabels()[1].set_fontweight("bold")
                ax.get_xticklabels()[1].set_color(BLUE_MAIN)
                ax.set_xlim(-0.28, 2.28)
                if c_idx == 0:
                    ax.set_ylim(0.04, 0.215)
                    ax.set_yticks([0.05, 0.10, 0.15, 0.20])
                    ax.set_ylabel(
                        plbl,
                        fontsize=6.6,
                        fontweight="bold",
                        rotation=0,
                        labelpad=14,
                        va="center",
                    )
                elif c_idx == 1:
                    ax.set_ylim(0.60, 0.780)
                    ax.set_yticks([0.62, 0.67, 0.72, 0.77])
                else:
                    ax.set_ylim(19.0, 45.0)
                    ax.set_yticks([20, 30, 40])
                ax.tick_params(axis="y", labelsize=5.1)
                ax.grid(axis="y", lw=0.45, alpha=0.8)
                ax.set_axisbelow(True)
                if r_idx == 0:
                    ax.set_title(
                        col_titles[c_idx], fontsize=6.4, fontweight="bold", pad=5
                    )
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            frameon=False,
            loc="lower center",
            bbox_to_anchor=(0.52, 0.002),
            ncol=4,
            fontsize=5.5,
            handlelength=1.05,
            handletextpad=0.28,
            columnspacing=0.85,
            markerscale=0.80,
        )
        fig.subplots_adjust(top=0.95, bottom=0.075)
        p_main = save_panel(fig, tmp / "sens_grid.pdf")

        x_left, x_right = 5.5, 180.5
        w_full = x_right - x_left
        h_main = w_full * measure_aspect(p_main)
        total_h = math.ceil(h_main + 6.0)
        out_dir.mkdir(parents=True, exist_ok=True)
        assemble_pdf_figure(
            stem="figS8",
            page=(183.0, float(total_h)),
            panels=[PdfPanel("", x_left, total_h - 3.0, w_full, p_main)],
            out_dir=out_dir,
        )


if __name__ == "__main__":
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
    build_sensitivity_fig(
        Path(os.environ.get("REALM_OUT_DIR", str(ROOT / "results"))), out_dir
    )
