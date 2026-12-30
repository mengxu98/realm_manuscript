import os
import math
import sys
import tempfile
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "functions"))

from thisplot import PdfPanel, assemble_pdf_figure, layout_equal_height_row
from style import (
    BLUE_MAIN,
    GRAY_DARK,
    GRAY_LIGHT,
    GRID,
    INK,
    METHOD_COLORS,
    MUTED,
    ORANGE,
    TEAL,
    TEAL_LIGHT,
    read_tsv,
    save_panel,
    setup_arial,
)


def build_figs6(res_root: Path, out_dir: Path) -> None:
    import pandas as pd

    uni = res_root / "unified_g5"
    pe = pd.read_table(uni / "part1_core_edges.tsv")
    cscc = pd.read_table(res_root / "g5_summary/cscc.tsv")
    p1 = pd.read_table(res_root / "g5_frozen/internal_scores.tsv")
    s5 = pd.read_table(res_root / "g5_summary/mechanisms.tsv").set_index("method")
    nc10 = [
        "Br5595",
        "Br8100",
        "HER2_A",
        "HER2_B",
        "HER2_C",
        "HER2_D",
        "HER2_E",
        "HER2_F",
        "HER2_G",
        "HER2_H",
    ]
    piv = (
        pe[pe["donor"].isin(nc10)]
        .groupby(["donor", "sample", "method"])["auroc_e"]
        .mean()
        .groupby(["donor", "method"])
        .mean()
        .unstack()
    )
    rng = np.random.default_rng(7141)

    def _boot(other):
        d = (piv["REALM"] - piv[other]).to_numpy()
        bs = d[rng.integers(0, len(d), size=(20000, len(d)))].mean(axis=1)
        return (
            float(d.mean()),
            float(np.quantile(bs, 0.025)),
            float(np.quantile(bs, 0.975)),
        )

    # Panel c data: 7-cohort equal-cohort Macro-F1 across 4 protocols + 10-donor IoU
    dec_methods = ["Initial", "Init_dual", "Core_noDual", "Dual_XWg", "REALM"]
    cohs7 = [
        "DLPFC_noncal",
        "HBRC1",
        "HER2st",
        "Melanoma",
        "MouseBrain",
        "STARmap",
        "XeniumROI",
    ]
    p_sub = p1[p1["method"].isin(dec_methods) & p1["cohort"].isin(cohs7)]
    sec = p_sub.groupby(
        ["cohort", "donor", "sample", "method", "protocol"], as_index=False
    )["macro"].mean()
    don = sec.groupby(["cohort", "donor", "method", "protocol"], as_index=False)[
        "macro"
    ].mean()
    coh = don.groupby(["cohort", "method", "protocol"], as_index=False)["macro"].mean()
    m4 = coh.groupby(["method", "protocol"])["macro"].mean().unstack().loc[dec_methods]
    m4["mean4"] = m4[
        ["auto_leiden", "exact_leiden", "gmm_oracle_k", "kmeans_oracle_k"]
    ].mean(axis=1)
    tests = pd.read_table(res_root / "g5_summary/internal_tests.tsv")
    cycle_p = tests.loc[
        (tests.other == "Init_dual") & (tests.metric == "island_iou"), "p"
    ].item()
    iou10 = s5.loc[dec_methods, "IoU_10"].to_dict()

    with tempfile.TemporaryDirectory(prefix="realm_figS6_") as td:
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
            ax.plot(
                [lo, hi],
                [yp[idx], yp[idx]],
                color=col,
                linewidth=1.4,
                solid_capstyle="round",
                zorder=2,
            )
            ax.scatter(
                mval,
                yp[idx],
                s=22,
                color=col,
                edgecolors="white",
                linewidths=0.55,
                zorder=3,
            )
            ax.text(
                1.02,
                yp[idx],
                f"{mval:+.3f}",
                transform=ax.get_yaxis_transform(),
                ha="left",
                va="center",
                fontsize=5.6,
                color=INK,
            )
        ax.set_yticks(yp)
        ax.set_yticklabels([it[0] for it in items], fontsize=5.3)
        ax.set_ylim(-0.6, len(items) - 0.4)
        ax.set_xlim(-0.008, 0.132)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.annotate(
            "REALM better",
            xy=(0.98, 0.08),
            xytext=(0.66, 0.08),
            xycoords="axes fraction",
            textcoords="axes fraction",
            ha="left",
            va="center",
            fontsize=5.6,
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
        ax.set_xlabel("Paired $\\Delta$AUROC$_e$ (REALM $-$ baseline, 95% CI)")
        ax.set_title("Mechanistic edge contrasts (10 non-cal.)", fontsize=6.5, pad=5)
        ax.grid(axis="x", linestyle="-", alpha=0.8)
        ax.grid(axis="y", linewidth=0.4, color=GRID)
        ax.set_axisbelow(True)
        p_a = save_panel(fig, tmp / "fs7a.pdf")

        fig, ax = plt.subplots(figsize=(3.85, 2.25))
        c_ord = ["REALM", "Initial", "PCA", "GraphPCA", "BANKSY_0.2", "BANKSY_0.8"]
        c_lbl = [
            "REALM",
            "Initial ($t$=0)",
            "PCA",
            "GraphPCA",
            "BANKSY 0.2",
            "BANKSY 0.8",
        ]
        c_lut = {(r.protocol, r.method): float(r.marker_r2) for r in cscc.itertuples()}
        yc = np.arange(len(c_ord))[::-1]
        v_auto = [c_lut[("auto_leiden", m)] for m in c_ord]
        v_ml = [c_lut[("matched_leiden", m)] for m in c_ord]
        v_km = [c_lut[("matched_kmeans", m)] for m in c_ord]
        b_cols = [
            METHOD_COLORS["REALM"]
            if m == "REALM"
            else (METHOD_COLORS["Initial"] if m == "Initial" else GRAY_LIGHT)
            for m in c_ord
        ]
        ax.barh(
            yc,
            v_auto,
            height=0.54,
            color=b_cols,
            edgecolor="none",
            alpha=0.90,
            zorder=2,
            label="Leiden auto (bar)",
        )
        ax.scatter(
            v_ml,
            yc + 0.11,
            s=22,
            color=TEAL,
            marker="D",
            edgecolors="white",
            linewidths=0.4,
            zorder=4,
            label="Leiden fixed $K$",
        )
        ax.scatter(
            v_km,
            yc - 0.11,
            s=22,
            facecolors="white",
            edgecolors=INK,
            marker="s",
            linewidths=0.85,
            zorder=4,
            label="$k$-means fixed $K$",
        )
        ax.set_yticks(yc)
        ax.set_yticklabels(c_lbl, fontsize=5.6)
        ax.get_yticklabels()[0].set_fontweight("bold")
        ax.get_yticklabels()[0].set_color(BLUE_MAIN)
        ax.set_xlim(0.0, 0.180)
        ax.set_ylim(-0.6, len(c_ord) - 0.4)
        ax.set_xlabel("Held-out marker $R^2$")
        ax.set_title(
            "cSCC automatic and fixed $K$ (4 patients)", fontsize=6.5, pad=6
        )
        ax.grid(axis="x", linestyle="-", alpha=0.8)
        ax.set_axisbelow(True)
        ax.legend(
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.48, -0.22),
            ncol=3,
            fontsize=5.55,
            handlelength=0.70,
            handleheight=0.60,
            handletextpad=0.22,
            columnspacing=0.55,
            markerscale=0.80,
        )
        p_b = save_panel(fig, tmp / "fs6b.pdf")

        # Panel c: Readout decoupling (7-cohort Auto F1 vs 9-donor small-region IoU)
        fig, ax1 = plt.subplots(figsize=(3.75, 2.30))
        pts = [
            (
                "Initial",
                "Initial ($t$=0)",
                METHOD_COLORS["Initial"],
                "o",
                28,
                (-0.005, 0.016),
                "left",
            ),
            ("Init_dual", "Init + dual", ORANGE, "s", 28, (0.005, -0.004), "left"),
            ("Core_noDual", "Pure iteration", TEAL, "^", 32, (-0.005, 0.006), "right"),
            ("Dual_XWg", "Raw-proj", GRAY_DARK, "D", 24, (-0.008, 0.004), "right"),
            ("REALM", "REALM (full)", BLUE_MAIN, "o", 38, (0.005, 0.009), "left"),
        ]
        coords = {
            m: (float(m4.loc[m, "auto_leiden"]), float(iou10[m])) for m in dec_methods
        }
        ax1.annotate(
            "",
            xy=coords["Init_dual"],
            xytext=coords["Initial"],
            arrowprops={
                "arrowstyle": "->,head_width=0.20,head_length=0.26",
                "color": MUTED,
                "lw": 1.0,
                "ls": "--",
                "shrinkA": 4.2,
                "shrinkB": 4.2,
            },
            zorder=2,
        )
        ax1.annotate(
            "",
            xy=coords["REALM"],
            xytext=coords["Init_dual"],
            arrowprops={
                "arrowstyle": "->,head_width=0.22,head_length=0.28",
                "color": BLUE_MAIN,
                "lw": 1.35,
                "shrinkA": 4.2,
                "shrinkB": 5.0,
            },
            zorder=3,
        )
        ax1.annotate(
            "",
            xy=coords["Core_noDual"],
            xytext=coords["Initial"],
            arrowprops={
                "arrowstyle": "->,head_width=0.18,head_length=0.24",
                "color": TEAL,
                "lw": 0.9,
                "ls": ":",
                "shrinkA": 4.2,
                "shrinkB": 4.5,
            },
            zorder=2,
        )
        d_f1_dual = coords["Init_dual"][0] - coords["Initial"][0]
        d_iou_dual = coords["Init_dual"][1] - coords["Initial"][1]
        ax1.text(
            0.419,
            0.247,
            f"Dual only\n({d_f1_dual:+.3f} F1, {d_iou_dual:+.3f} IoU)",
            fontsize=5.2,
            color=MUTED,
            ha="center",
            va="top",
            linespacing=1.15,
        )
        d_f1_cyc = coords["REALM"][0] - coords["Init_dual"][0]
        d_iou_cyc = coords["REALM"][1] - coords["Init_dual"][1]
        ax1.text(
            0.502,
            0.280,
            f"+ Cycle\n({d_f1_cyc:+.3f} F1,\n{d_iou_cyc:+.3f} IoU,\n$P$={cycle_p:.3f})",
            fontsize=5.0,
            color=BLUE_MAIN,
            fontweight="bold",
            ha="left",
            va="center",
            linespacing=1.15,
        )
        for m, lbl, col, mk, sz, (dx, dy), ha in pts:
            xv, yv = coords[m]
            ax1.scatter(
                xv,
                yv,
                s=sz,
                color=col,
                marker=mk,
                edgecolors="white",
                linewidths=0.6,
                zorder=5 if m == "REALM" else 4,
            )
            ax1.text(
                xv + dx,
                yv + dy,
                lbl,
                fontsize=5.2 if m != "REALM" else 5.5,
                fontweight="bold" if m == "REALM" else "normal",
                color=BLUE_MAIN if m == "REALM" else INK,
                ha=ha,
                va="center",
                zorder=6,
            )
        ax1.set_xlim(0.368, 0.556)
        ax1.set_ylim(0.228, 0.386)
        ax1.set_xlabel("7-cohort automatic Leiden macro F1")
        ax1.set_ylabel("9-donor small-region IoU")
        ax1.set_title("Readout decoupling: F1 vs. IoU", fontsize=6.5, pad=5)
        ax1.grid(True, linestyle="-", alpha=0.8)
        ax1.set_axisbelow(True)
        p_c = save_panel(fig, tmp / "fs6c.pdf")

        # Panel d: 7-cohort four-protocol summary
        fig, ax2 = plt.subplots(figsize=(3.85, 2.30))
        r_ord = ["REALM", "Dual_XWg", "Core_noDual", "Init_dual", "Initial"]
        r_lbl = [
            "REALM (full)",
            "Raw-proj",
            "Pure iteration",
            "Init + dual",
            "Initial ($t$=0)",
        ]
        yr = np.arange(len(r_ord))[::-1]
        v_m4 = [float(m4.loc[m, "mean4"]) for m in r_ord]
        v_auto7 = [float(m4.loc[m, "auto_leiden"]) for m in r_ord]
        v_tgt7 = [float(m4.loc[m, "exact_leiden"]) for m in r_ord]
        r_cols = [
            BLUE_MAIN
            if m == "REALM"
            else (
                ORANGE
                if m == "Init_dual"
                else (TEAL_LIGHT if m == "Core_noDual" else GRAY_LIGHT)
            )
            for m in r_ord
        ]
        ax2.barh(
            yr,
            v_m4,
            height=0.54,
            color=r_cols,
            edgecolor="none",
            alpha=0.88,
            zorder=2,
            label="4-protocol mean (bar)",
        )
        ax2.scatter(
            v_auto7,
            yr + 0.11,
            s=20,
            color=INK,
            marker="o",
            edgecolors="white",
            linewidths=0.4,
            zorder=4,
            label="Auto Leiden",
        )
        ax2.scatter(
            v_tgt7,
            yr - 0.11,
            s=20,
            color=TEAL,
            marker="D",
            edgecolors="white",
            linewidths=0.4,
            zorder=4,
            label="Target-$K$ Leiden",
        )
        for idx, val in enumerate(v_m4):
            ax2.text(
                max(val, v_auto7[idx], v_tgt7[idx]) + 0.008,
                yr[idx],
                f"{val:.3f}",
                ha="left",
                va="center",
                fontsize=5.4,
                fontweight="bold" if r_ord[idx] == "REALM" else "normal",
                color=BLUE_MAIN if r_ord[idx] == "REALM" else INK,
            )
        ax2.set_yticks(yr)
        ax2.set_yticklabels(r_lbl, fontsize=5.5)
        ax2.get_yticklabels()[0].set_fontweight("bold")
        ax2.get_yticklabels()[0].set_color(BLUE_MAIN)
        ax2.set_xlim(0.0, 0.595)
        ax2.set_ylim(-0.6, len(r_ord) - 0.4)
        ax2.set_xlabel("7-cohort macro F1")
        ax2.set_title("Four-protocol summary (7 cohorts)", fontsize=6.5, pad=6)
        ax2.grid(axis="x", linestyle="-", alpha=0.8)
        ax2.set_axisbelow(True)
        ax2.legend(
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.46, -0.22),
            ncol=3,
            fontsize=5.3,
            handlelength=0.70,
            handleheight=0.60,
            handletextpad=0.22,
            columnspacing=0.50,
            markerscale=0.80,
        )
        p_d = save_panel(fig, tmp / "fs6d.pdf")

        h_r1, [(x_a, w_a), (x_b, w_b)] = layout_equal_height_row(
            [p_a, p_b], x_left=5.5, x_right=180.5, gap_col=6.5
        )
        h_r2, [(x_c, w_c), (x_d, w_d)] = layout_equal_height_row(
            [p_c, p_d], x_left=5.5, x_right=180.5, gap_col=6.5
        )
        m_top, m_bot, gap_row = 2.2, 2.0, 5.5
        total_h = math.ceil(m_top + h_r1 + gap_row + h_r2 + m_bot)
        y1 = total_h - m_top
        y2 = y1 - h_r1 - gap_row

        out_dir.mkdir(parents=True, exist_ok=True)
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
    build_figs6(Path(os.environ.get("REALM_OUT_DIR", str(ROOT / "results"))), out_dir)


if __name__ == "__main__":
    main()
