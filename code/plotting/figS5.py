import math
import os
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "functions"))

from thisplot import (
    PdfPanel,
    assemble_pdf_figure,
    layout_equal_height_row,
    measure_aspect,
)
from style import (
    BLUE_MAIN,
    GRAY_DARK,
    INK,
    METHOD_COLORS,
    NAVY,
    ORANGE,
    TEAL,
    save_panel,
    setup_arial,
)


def build_fig_s9(res_root: Path, out_dir: Path) -> None:
    setup_arial()
    ms = pd.read_table(res_root / "unified_g5" / "part2_merfish_seqfish_g5.tsv")
    wb_path = res_root / "unified_g5" / "whole_breakdown.tsv"
    if wb_path.exists():
        w = pd.read_table(wb_path)
    else:
        fv = res_root / "final_validation"
        w = pd.concat(
            [pd.read_table(fv / "whole1.tsv"), pd.read_table(fv / "whole2.tsv")],
            ignore_index=True,
        )
    x = pd.read_table(res_root / "wholeslide_scaling" / "realm_scaling.tsv")

    m_styles = {
        "REALM": (METHOD_COLORS["REALM"], "o", 42, "REALM (adaptive)"),
        "Initial": (METHOD_COLORS["Initial"], "D", 30, "Initial ($t$=0)"),
        "Fixed_v1": (METHOD_COLORS["Fixed_v1"], "^", 30, "Fixed (0.6/3.5)"),
        "PCA": (METHOD_COLORS["PCA"], "s", 30, "PCA"),
    }

    with tempfile.TemporaryDirectory(prefix="realm_figs9_") as td:
        tmp = Path(td)
        fig, axes = plt.subplots(
            1, 3, figsize=(7.25, 1.98), gridspec_kw={"wspace": 0.25}
        )
        panel_specs = [
            (
                "merfish",
                "auto_leiden",
                "MERFISH Auto Leiden (12 sec.)",
                (0.31, 0.46),
                (0.34, 0.63),
            ),
            (
                "merfish",
                "exact_leiden",
                "MERFISH Target-$K$ Leiden (12 sec.)",
                (0.37, 0.46),
                (0.32, 0.45),
            ),
            (
                "seqfish",
                "auto_leiden",
                "seqFISH Auto Leiden (19,416 cells)",
                (0.27, 0.52),
                (0.28, 0.61),
            ),
        ]
        seen_leg = {}
        for j, (ds, prot, ttl, xlim, ylim) in enumerate(panel_specs):
            ax = axes[j]
            sub = (
                ms[(ms["cohort"] == ds) & (ms["protocol"] == prot)]
                .groupby("method")[["macro", "ari"]]
                .mean()
            )
            if "Initial" in sub.index and "REALM" in sub.index:
                ax.annotate(
                    "",
                    xy=(sub.loc["REALM", "macro"], sub.loc["REALM", "ari"]),
                    xytext=(sub.loc["Initial", "macro"], sub.loc["Initial", "ari"]),
                    arrowprops={
                        "arrowstyle": "->",
                        "color": BLUE_MAIN,
                        "lw": 1.15,
                        "shrinkA": 4.5,
                        "shrinkB": 4.5,
                    },
                    zorder=3,
                )
            for m in ["REALM", "Initial", "Fixed_v1", "PCA"]:
                if m not in sub.index:
                    continue
                row = sub.loc[m]
                col, mk, sz, lbl = m_styles[m]
                h = ax.scatter(
                    row["macro"],
                    row["ari"],
                    s=sz,
                    c=col,
                    marker=mk,
                    edgecolors="white",
                    linewidths=0.45,
                    zorder=5 if m == "REALM" else 4,
                )
                if m not in seen_leg:
                    seen_leg[m] = (h, lbl)
            if "REALM" in sub.index:
                rx, ry = sub.loc["REALM", "macro"], sub.loc["REALM", "ari"]
                if j == 1:
                    ax.annotate(
                        "REALM",
                        (rx, ry),
                        xytext=(-8, 2),
                        textcoords="offset points",
                        ha="right",
                        va="center",
                        fontsize=5.6,
                        color=BLUE_MAIN,
                        fontweight="bold",
                    )
                elif j == 0:
                    ax.annotate(
                        "REALM",
                        (rx, ry),
                        xytext=(-2, 8),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=5.6,
                        color=BLUE_MAIN,
                        fontweight="bold",
                    )
                else:
                    ax.annotate(
                        "REALM",
                        (rx, ry),
                        xytext=(-6, 8),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=5.6,
                        color=BLUE_MAIN,
                        fontweight="bold",
                    )
            if "PCA" in sub.index:
                px, py = sub.loc["PCA", "macro"], sub.loc["PCA", "ari"]
                off_p = (7, -2) if j != 1 else (-14, -10)
                ax.annotate(
                    "PCA",
                    (px, py),
                    xytext=off_p,
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=5.6,
                    color=GRAY_DARK,
                )
            ax.annotate(
                "Better",
                xy=(0.97, 0.96),
                xytext=(0.82, 0.86),
                xycoords="axes fraction",
                textcoords="axes fraction",
                ha="right",
                va="top",
                fontsize=5.55,
                color=INK,
                fontweight="bold",
                arrowprops={
                    "arrowstyle": "->",
                    "color": INK,
                    "lw": 0.85,
                    "shrinkA": 1,
                    "shrinkB": 1,
                },
            )
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_xlabel("Cell-class Macro-F1", fontsize=6.1)
            if j == 0:
                ax.set_ylabel("Cell-class ARI", fontsize=6.1)
            ax.set_title(ttl, fontsize=6.2, pad=5)
            ax.grid(True, linestyle="-", alpha=0.75)
            ax.set_axisbelow(True)
        fig.subplots_adjust(bottom=0.28)
        leg_ord = ["REALM", "Initial", "Fixed_v1", "PCA"]
        fig.legend(
            [seen_leg[m][0] for m in leg_ord],
            [seen_leg[m][1] for m in leg_ord],
            frameon=False,
            loc="lower center",
            bbox_to_anchor=(0.51, -0.02),
            ncol=4,
            fontsize=5.6,
            handletextpad=0.12,
            columnspacing=0.80,
            markerscale=0.80,
        )
        p_a = save_panel(fig, tmp / "s9_a.pdf")

        fig, ax = plt.subplots(figsize=(3.55, 1.65))
        y_pos = np.array([1, 0])
        left = np.zeros(2)
        for name, col, c in [
            ("Load", "load_s", GRAY_DARK),
            ("Embed", "embed_s", BLUE_MAIN),
            ("Cluster", "cluster_s", ORANGE),
        ]:
            vals = w[col].to_numpy()
            ax.barh(
                y_pos,
                vals,
                left=left,
                color=c,
                height=0.44,
                edgecolor="none",
                label=name,
            )
            left = left + vals
        for yi, row in zip(y_pos, w.itertuples()):
            tot = row.load_s + row.embed_s + row.cluster_s
            ax.text(
                row.load_s + row.embed_s * 0.5,
                yi,
                f"{row.embed_s:.0f} s",
                va="center",
                ha="center",
                fontsize=5.6,
                color="white",
                fontweight="bold",
            )
            ax.text(
                row.load_s + row.embed_s + row.cluster_s * 0.5,
                yi,
                f"{row.cluster_s:.0f} s",
                va="center",
                ha="center",
                fontsize=5.6,
                color="white",
                fontweight="bold",
            )
            ax.text(
                tot + 2.5,
                yi,
                f"{tot:.1f} s",
                va="center",
                ha="left",
                fontsize=5.7,
                color=INK,
                fontweight="bold",
            )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(["Rep1\n(158k)", "Rep2\n(114k)"], fontsize=6.0)
        ax.set_ylim(-0.55, 1.85)
        ax.set_xlim(
            0,
            max(
                120.0, float((w["load_s"] + w["embed_s"] + w["cluster_s"]).max()) * 1.24
            ),
        )
        ax.set_xlabel("Wall time (s)", fontsize=6.4)
        ax.set_title("Whole-slide Xenium breakdown", fontsize=6.8, pad=5)
        ax.grid(axis="x", linestyle="-", alpha=0.8)
        ax.set_axisbelow(True)
        ax.legend(
            frameon=False,
            ncol=3,
            loc="upper right",
            bbox_to_anchor=(0.99, 0.99),
            fontsize=5.6,
            handlelength=0.70,
            handleheight=0.60,
            columnspacing=0.55,
            handletextpad=0.24,
        )
        p_b = save_panel(fig, tmp / "s9_b.pdf")

        fig, ax = plt.subplots(figsize=(3.55, 1.65))
        nx = x.n_spots.to_numpy() / 1000.0
        rss = x.peak_rss_mb.to_numpy() / 1024.0
        cg = x.total_cg_iters.to_numpy()
        ax.fill_between(nx, 0, rss, color=BLUE_MAIN, alpha=0.10, linewidth=0)
        l1 = ax.plot(
            nx,
            rss,
            "-o",
            ms=3.8,
            color=BLUE_MAIN,
            lw=1.35,
            markeredgecolor="white",
            markeredgewidth=0.45,
            label="Peak RSS (GiB)",
        )
        ax.annotate(
            f"{rss[0]:.1f} GiB",
            (nx[0], rss[0]),
            xytext=(-2, 9),
            textcoords="offset points",
            ha="left",
            fontsize=5.6,
            color=NAVY,
        )
        ax.annotate(
            f"{rss[-1]:.1f} GiB",
            (nx[-1], rss[-1]),
            xytext=(-34, 4),
            textcoords="offset points",
            ha="left",
            fontsize=5.6,
            color=NAVY,
            fontweight="bold",
        )
        ax.set_xticks([5, 50, 100, 150, 200])
        ax.set_xticklabels(["5k", "50k", "100k", "150k", "200k"], fontsize=5.9)
        ax.set_ylim(0.0, max(3.6, float(rss.max()) * 1.20))
        ax.set_xlim(-5, 212)
        ax.set_xlabel("Observations (2,000 genes)", fontsize=6.4)
        ax.set_ylabel("Peak RSS (GiB)", color=BLUE_MAIN, fontsize=6.3)
        ax.tick_params(axis="y", colors=BLUE_MAIN)
        ax.grid(axis="y", linestyle="-", alpha=0.8)
        ax.set_axisbelow(True)
        ax2 = ax.twinx()
        l2 = ax2.plot(
            nx,
            cg / 1000.0,
            "--s",
            ms=3.0,
            color=TEAL,
            lw=1.1,
            markeredgecolor="white",
            markeredgewidth=0.35,
            label="Total CG iters (k)",
        )
        ax2.set_ylim(0.0, 2.4)
        ax2.set_ylabel("Total CG iters (×10³)", color=TEAL, fontsize=6.1)
        ax2.tick_params(axis="y", colors=TEAL)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(True)
        ax2.spines["right"].set_color(TEAL)
        ax2.spines["right"].set_linewidth(0.55)
        ax.set_title("Isolated memory & solver stability", fontsize=6.8, pad=5)
        lines = l1 + l2
        ax.legend(
            lines,
            [l.get_label() for l in lines],
            frameon=False,
            loc="upper left",
            fontsize=5.55,
            handlelength=0.95,
            handletextpad=0.28,
            markerscale=0.80,
        )
        p_c = save_panel(fig, tmp / "s9_c.pdf")

        x_left, x_right = 5.5, 180.5
        w_full = x_right - x_left
        h1 = w_full * measure_aspect(p_a)
        h2, pos2 = layout_equal_height_row(
            [p_b, p_c], x_left=x_left, x_right=x_right, gap_col=6.5
        )
        m_top, m_bot, gap_row = 2.2, 2.0, 4.2
        total_h = math.ceil(m_top + h1 + gap_row + h2 + m_bot)
        y1 = total_h - m_top
        y2 = y1 - h1 - gap_row
        out_dir.mkdir(parents=True, exist_ok=True)
        assemble_pdf_figure(
            stem="figS5",
            page=(183.0, float(total_h)),
            panels=[
                PdfPanel(
                    "a", x_left, y1, w_full, p_a, label_x=x_left - 3.6, label_y=y1
                ),
                PdfPanel(
                    "b",
                    pos2[0][0],
                    y2,
                    pos2[0][1],
                    p_b,
                    label_x=pos2[0][0] - 3.6,
                    label_y=y2,
                ),
                PdfPanel(
                    "c",
                    pos2[1][0],
                    y2,
                    pos2[1][1],
                    p_c,
                    label_x=pos2[1][0] - 3.6,
                    label_y=y2,
                ),
            ],
            out_dir=out_dir,
        )


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
    build_fig_s9(Path(os.environ.get("REALM_OUT_DIR", str(ROOT / "results"))), out_dir)


if __name__ == "__main__":
    main()
