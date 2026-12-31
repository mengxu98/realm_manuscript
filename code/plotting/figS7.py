import os
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Dict, List
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "functions"))

from thisplot import (
    PdfPanel,
    assemble_pdf_figure,
    layout_equal_height_row,
    measure_aspect,
)
from style import (
    AMBER,
    BLUE_MAIN,
    COHORT_COLORS,
    GRAY_DARK,
    INK,
    MYELOID_UMAP_PAL,
    ORANGE,
    PBMC_UMAP_PAL,
    PURPLE,
    RED,
    TEAL,
    lineage_group,
    read_tsv,
    save_panel,
    set_square_umap,
    setup_arial,
    style_umap_corner_axes,
)


def build_fig_s1(res_root: Path, out_dir: Path) -> None:
    ab_dir = res_root / "ablation_calibration"
    benchmark_dir = res_root / "benchmark_runs"

    traj = read_tsv(benchmark_dir / "convergence_trajectories.tsv")
    diag_dev = read_tsv(ab_dir / "phase35_gmm_diag_donor_equal.tsv")
    sc_npz = np.load(benchmark_dir / "scrna_all_umaps.npz")
    sc_meta = json.loads((benchmark_dir / "scrna_all_umaps_meta.json").read_text())
    sc_g5 = read_tsv(res_root / "unified_g5" / "part2_scrna_g5.tsv")

    def _sc_m(ds: str, mkey: str, proto: str, col: str) -> float:
        m = "Initial" if mkey == "static" else mkey
        return float(
            np.mean(
                [
                    float(r[col])
                    for r in sc_g5
                    if r["dataset"] == ds
                    and r["method"] == m
                    and r["protocol"] == proto
                ]
            )
        )

    with tempfile.TemporaryDirectory(prefix="realm_figs2_") as td:
        tmp = Path(td)

        fig, ax = plt.subplots(figsize=(3.85, 2.05))
        cohort_specs = [
            (
                "mouse_brain_ant1",
                "Mouse brain (52 dom.)",
                COHORT_COLORS["MouseBrain"],
                "o",
                "-",
            ),
            (
                "xenium_rep1_ws",
                "Xenium Rep1 WS (158k)",
                COHORT_COLORS["XeniumWS"],
                "*",
                "-",
            ),
            (
                "xenium_rep1_roi",
                "Xenium Rep1 ROI",
                COHORT_COLORS["XeniumROI"],
                "^",
                "--",
            ),
            ("HBRC1", "HBRC1 breast ($K$=20)", COHORT_COLORS["HBRC1"], "s", "-"),
            (
                "melanoma_thrane",
                "Melanoma (280 spots)",
                COHORT_COLORS["Melanoma"],
                "d",
                "-.",
            ),
            ("DLPFC_151673", "DLPFC 151673", COHORT_COLORS["DLPFC"], "v", ":"),
            ("paul15", "Paul15 scRNA (\u03c9=0)", COHORT_COLORS["Paul15"], "P", "--"),
            ("pbmc3k", "PBMC 3k scRNA (\u03c9=0)", COHORT_COLORS["PBMC3k"], "X", ":"),
        ]
        by_c: Dict[str, List[dict]] = {}
        for r in traj:
            by_c.setdefault(r["cohort"], []).append(r)
        max_it = 0
        min_re = 1.0
        for key, lbl, col, mk, ls in cohort_specs:
            sub = sorted(by_c[key], key=lambda x: int(x["iter"]))
            xs = [int(r["iter"]) for r in sub]
            ys = [float(r["rel_energy"]) for r in sub]
            max_it = max(max_it, max(xs))
            min_re = min(min_re, min(ys))
            ax.plot(
                xs,
                ys,
                color=col,
                marker=mk,
                linestyle=ls,
                markersize=3.0 if mk != "*" else 4.4,
                linewidth=1.15,
                label=lbl,
            )
        ax.set_xticks(range(max_it + 1))
        ax.set_ylim(min(0.946, min_re - 0.008), 1.003)
        ax.set_xlabel("Iteration $t$")
        ax.set_ylabel("Relative energy $J^{(t)} / J^{(0)}$")
        ax.set_title("Monotonic energy descent across cohorts", pad=6, fontsize=6.9)
        ax.grid(True, linestyle="-", alpha=0.8)
        ax.set_axisbelow(True)
        ax.legend(
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.48, -0.22),
            ncol=2,
            fontsize=5.55,
            handlelength=0.95,
            handletextpad=0.28,
            columnspacing=0.80,
            labelspacing=0.20,
            markerscale=0.80,
        )
        p_a = save_panel(fig, tmp / "fs4a.pdf")

        fig, ax = plt.subplots(figsize=(3.35, 2.05))
        heads = [
            "leiden_matched_k",
            "gmm_oracle_k",
            "kmeans_oracle_k",
            "leiden_estimated_k",
        ]
        h_lbl = [
            "Target-$K$\nLeiden",
            "Known-$K$\nGMM",
            "Known-$K$\n$k$-means",
            "Auto\nLeiden",
        ]
        cfgs = [
            ("A0_OpenLoop", GRAY_DARK, "Initial ($t$=0)"),
            ("A4_frozen", ORANGE, "Uncalibrated"),
            ("A4_te30_ts50_mres08", BLUE_MAIN, "REALM"),
        ]
        lookup = {
            (r["config"], r["clustering_head"]): float(r["macro_f1"]) for r in diag_dev
        }
        x = np.arange(len(heads))
        w = 0.24
        for i, (ck, col, lbl) in enumerate(cfgs):
            vals = [lookup[(ck, hd)] for hd in heads]
            ax.bar(
                x + (i - 1) * w,
                vals,
                width=w,
                color=col,
                edgecolor="none",
                linewidth=0,
                label=lbl,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(h_lbl, fontsize=5.7)
        ax.set_ylim(0.35, 0.55)
        ax.set_yticks([0.35, 0.40, 0.45, 0.50, 0.55])
        ax.set_ylabel("Macro-F1 (calibration mean)")
        ax.set_title("Damping calibration", pad=6, fontsize=6.9)
        ax.grid(axis="y", linestyle="-", alpha=0.8)
        ax.set_axisbelow(True)
        ax.legend(
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.50, -0.22),
            ncol=3,
            fontsize=5.55,
            handlelength=0.70,
            handleheight=0.60,
            handletextpad=0.24,
            columnspacing=0.42,
        )
        p_b = save_panel(fig, tmp / "fs4b.pdf")

        m_ord = [
            ("PCA", "PCA"),
            ("LapEigen", "LapEigen"),
            ("DiffMap", "DiffMap"),
            ("static", "Initial ($t$ = 0)"),
            ("REALM", "REALM"),
        ]

        lin_order = [
            "Erythroid",
            "MEP",
            "Megakaryocyte",
            "GMP",
            "Monocyte",
            "Neutrophil",
            "Baso / DC",
        ]
        lin_pal = MYELOID_UMAP_PAL
        p_doms = sc_meta["paul15__domains"]
        p_y = sc_npz["paul15__y_true"]
        p_cols = [lin_pal[lineage_group(p_doms[int(i)])] for i in p_y]
        p_mts = sc_meta["paul15__metrics"]
        fig, axes = plt.subplots(
            1, 5, figsize=(7.4, 1.84), gridspec_kw={"wspace": 0.16}
        )
        for idx, (mkey, mlbl) in enumerate(m_ord):
            ax = axes[idx]
            um = sc_npz[f"paul15__{mkey}__umap"]
            ari_v = _sc_m("Paul15", mkey, "auto_leiden", "ari")
            nmi_v = _sc_m("Paul15", mkey, "auto_leiden", "nmi")
            ax.scatter(
                um[:, 0],
                um[:, 1],
                c=p_cols,
                s=1.7,
                alpha=0.90,
                linewidths=0,
                rasterized=True,
            )
            set_square_umap(ax, um, pad=0.06)
            style_umap_corner_axes(ax, show_y=True, frac=0.19, fontsize=5.1)
            if idx == 0:
                ax.text(
                    -0.20,
                    0.50,
                    "Mouse myeloid",
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    rotation=90,
                    fontsize=5.9,
                    fontweight="bold",
                    color=INK,
                )
            ax.set_title(
                f"{mlbl}\nAuto ARI={ari_v:.3f}, NMI={nmi_v:.3f}",
                fontsize=5.6,
                color=BLUE_MAIN if mkey == "REALM" else INK,
                fontweight="bold" if mkey == "REALM" else "normal",
                pad=3,
            )
        fig.subplots_adjust(bottom=0.22)
        p_h = [
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=lin_pal[l],
                markersize=3.0,
                label=l,
            )
            for l in lin_order
        ]
        fig.legend(
            handles=p_h,
            frameon=False,
            loc="lower center",
            bbox_to_anchor=(0.51, -0.02),
            ncol=7,
            fontsize=5.5,
            handletextpad=0.14,
            columnspacing=0.58,
        )
        p_c = save_panel(fig, tmp / "fs4c.pdf")

        pb_doms = sc_meta["pbmc3k__domains"]
        pb_y = sc_npz["pbmc3k__y_true"]
        pb_pal = PBMC_UMAP_PAL
        pb_cols = [pb_pal[int(i) % len(pb_pal)] for i in pb_y]
        pb_mts = sc_meta["pbmc3k__metrics"]
        fig, axes = plt.subplots(
            1, 5, figsize=(7.4, 1.88), gridspec_kw={"wspace": 0.16}
        )
        for idx, (mkey, mlbl) in enumerate(m_ord):
            ax = axes[idx]
            um = sc_npz[f"pbmc3k__{mkey}__umap"]
            f1_v = _sc_m("PBMC3k", mkey, "auto_leiden", "macro")
            ari_v = _sc_m("PBMC3k", mkey, "exact_leiden", "ari")
            ax.scatter(
                um[:, 0],
                um[:, 1],
                c=pb_cols,
                s=1.8,
                alpha=0.90,
                linewidths=0,
                rasterized=True,
            )
            set_square_umap(ax, um, pad=0.06)
            style_umap_corner_axes(ax, show_y=True, frac=0.19, fontsize=5.1)
            if idx == 0:
                ax.text(
                    -0.20,
                    0.50,
                    "Human PBMC 3k",
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    rotation=90,
                    fontsize=5.9,
                    fontweight="bold",
                    color=INK,
                )
            ax.set_title(
                f"{mlbl}\nAuto F1={f1_v:.3f}, Tgt ARI={ari_v:.3f}",
                fontsize=5.5,
                color=BLUE_MAIN if mkey == "REALM" else INK,
                fontweight="bold" if mkey == "REALM" else "normal",
                pad=3,
            )
        fig.subplots_adjust(bottom=0.22)
        pb_short = [
            d.replace(" Monocytes", " Mono")
            .replace(" cells", "")
            .replace("Dendritic", "DC")
            .replace("Megakaryocytes", "Mk")
            for d in pb_doms
        ]
        pb_h = [
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=pb_pal[i % len(pb_pal)],
                markersize=3.0,
                label=pb_short[i],
            )
            for i in range(len(pb_short))
        ]
        fig.legend(
            handles=pb_h,
            frameon=False,
            loc="lower center",
            bbox_to_anchor=(0.51, -0.02),
            ncol=8,
            fontsize=5.4,
            handletextpad=0.12,
            columnspacing=0.45,
        )
        p_d = save_panel(fig, tmp / "fs4d.pdf")

        x_left, x_right = 5.5, 180.5
        w_full = x_right - x_left
        h_r1, [(x_a, w_a), (x_b, w_b)] = layout_equal_height_row(
            [p_a, p_b], x_left=x_left, x_right=x_right, gap_col=6.5
        )
        h_r2 = w_full * measure_aspect(p_c)
        h_r3 = w_full * measure_aspect(p_d)
        m_top, m_bot, gap = 2.2, 2.0, 4.0
        total_h = math.ceil(m_top + h_r1 + gap + h_r2 + gap + h_r3 + m_bot)
        y1 = total_h - m_top
        y2 = y1 - h_r1 - gap
        y3 = y2 - h_r2 - gap

        assemble_pdf_figure(
            stem="figS7",
            page=(183.0, float(total_h)),
            panels=[
                PdfPanel("a", x_a, y1, w_a, p_a, label_x=x_a - 3.6, label_y=y1),
                PdfPanel("b", x_b, y1, w_b, p_b, label_x=x_b - 3.6, label_y=y1),
                PdfPanel(
                    "c", x_left, y2, w_full, p_c, label_x=x_left - 3.6, label_y=y2
                ),
                PdfPanel(
                    "d", x_left, y3, w_full, p_d, label_x=x_left - 3.6, label_y=y3
                ),
            ],
            out_dir=out_dir,
        )


def main() -> None:
    setup_arial()
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
    build_fig_s1(Path(os.environ.get("REALM_OUT_DIR", str(ROOT / "results"))), out_dir)


if __name__ == "__main__":
    main()
