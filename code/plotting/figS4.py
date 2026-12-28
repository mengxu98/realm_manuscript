import os
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import List
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "functions"))

from thisplot import PdfPanel, assemble_pdf_figure, measure_aspect
from style import BLUE_MAIN, INK, save_panel, setup_arial


def _xenium_ws_palette() -> List[str]:
    return [
        "#2177B8",
        "#6BAED6",
        "#1B9E77",
        "#D95F02",
        "#E7298A",
        "#7570B3",
        "#A6CEE3",
        "#C0392B",
        "#CAB2D6",
        "#E6AB02",
        "#A6761D",
        "#FDBF6F",
        "#66A61E",
        "#00A087",
        "#B15928",
        "#FF7F00",
        "#B2BEC3",
    ]


def _xenium_roi_palette() -> List[str]:
    return [
        "#2177B8",
        "#6BAED6",
        "#1B9E77",
        "#D95F02",
        "#E7298A",
        "#7570B3",
        "#E6AB02",
        "#A6761D",
        "#66A61E",
        "#00A087",
        "#B2BEC3",
        "#C0392B",
    ]


def _short_xenium(name: str) -> str:
    return (
        name.replace("_Cells", "")
        .replace("Invasive_Tumor", "Inv. Tumor")
        .replace("Prolif_Inv. Tumor", "Prolif. Tumor")
        .replace("Macrophages_", "Mac")
        .replace("Myoepi_", "Myo-")
        .replace("Perivascular-Like", "Perivasc.")
        .replace("Endothelial", "Endo")
        .replace("Stromal", "Stroma")
        .replace("_", " ")
    )


def build_fig_s4(res_root: Path, out_dir: Path) -> None:
    benchmark_dir = res_root / "benchmark_runs"
    u_dir = res_root / "unified_g5"
    gal_npz = np.load(benchmark_dir / "gallery_spatial.npz")
    s3_fix = np.load(u_dir / "viz_s3_s5_fix.npz")
    gal_meta = json.loads((benchmark_dir / "gallery_spatial_meta.json").read_text())
    ws_g5 = {(r["slide"], r["method"], r["protocol"]): [] for r in []}
    import csv

    with open(u_dir / "part2_wholeslide_xenium_g5.tsv") as f:
        ws_rows = list(csv.DictReader(f, delimiter="\t"))
    with open(u_dir / "unified_26sections_all_methods_g5.tsv") as f:
        roi_rows = [
            r
            for r in csv.DictReader(f, delimiter="\t")
            if r["cohort"] == "XeniumROI" and r["protocol"] == "exact_leiden"
        ]
    ws_pal = _xenium_ws_palette()
    roi_pal = _xenium_roi_palette()

    def _ws_metric(sl: str, m: str) -> tuple[float, float]:
        sub = [
            r
            for r in ws_rows
            if r["slide"] == sl
            and r["method"] == m
            and r["protocol"] == "kmeans_oracle_k"
        ]
        return float(np.mean([float(r["macro"]) for r in sub])), float(
            np.mean([float(r["ari"]) for r in sub])
        )

    def _roi_metric(sample: str, m: str) -> tuple[float, float]:
        sub = [r for r in roi_rows if r["sample"] == sample and r["method"] == m]
        return float(np.mean([float(r["macro"]) for r in sub])), float(
            np.mean([float(r["ari"]) for r in sub])
        )

    from scipy.optimize import linear_sum_assignment

    def _align(yt: np.ndarray, yp: np.ndarray) -> np.ndarray:
        ut, up = np.unique(yt), np.unique(yp)
        cm = np.zeros((len(ut), len(up)), dtype=np.int64)
        for i, t in enumerate(ut):
            mt = yt == t
            for j, p in enumerate(up):
                cm[i, j] = int(np.sum(mt & (yp == p)))
        r, c = linear_sum_assignment(-cm)
        lut = {int(up[j]): int(ut[i]) for i, j in zip(r, c)}
        nxt = int(ut.max()) + 1
        for p in up:
            if int(p) not in lut:
                lut[int(p)] = nxt
                nxt += 1
        return np.array([lut[int(p)] for p in yp], dtype=np.int64)

    cols = [
        ("GT", "Ground Truth", None),
        ("GraphPCA", "GraphPCA", "GraphPCA"),
        ("BANKSY", "BANKSY (0.2)", "BANKSY_0.2"),
        ("CellCharter", "CellCharter", "CellCharter"),
        ("static", "Initial ($t$ = 0)", "Initial"),
        ("REALM", "REALM", "REALM"),
    ]

    with tempfile.TemporaryDirectory(prefix="realm_figs8_") as td:
        tmp = Path(td)
        row_paths: List[Path] = []

        for r_idx, (tag, sl_name, roi_tag, r_lbl, add_leg) in enumerate(
            [
                (
                    "xenium_rep1_ws",
                    "Xenium_Rep1_WS",
                    "xenium_rep1_roi",
                    "Xenium Rep1 WS\n(158,030, $K$=17)",
                    False,
                ),
                (
                    "xenium_rep2_ws",
                    "Xenium_Rep2_WS",
                    "xenium_rep2_roi",
                    "Xenium Rep2 WS\n(114,483, $K$=17)",
                    True,
                ),
            ]
        ):
            coords = gal_npz[f"{tag}__coords"]
            y_true = gal_npz[f"{tag}__y_true"]
            doms = gal_meta[f"{tag}__domains"]
            rc = gal_npz[f"{roi_tag}__coords"]
            rx0, rx1 = float(rc[:, 0].min()), float(rc[:, 0].max())
            ry0, ry1 = float(rc[:, 1].min()), float(rc[:, 1].max())

            fig, axes = plt.subplots(
                1,
                6,
                figsize=(7.4, 1.24 if not add_leg else 1.38),
                gridspec_kw={"wspace": 0.04},
            )
            for c_idx, (m_key, m_title, u_meth) in enumerate(cols):
                ax = axes[c_idx]
                if m_key == "GT":
                    lbls = y_true
                    sub_t = m_title if r_idx == 0 else "Ground Truth"
                else:
                    npz_p = u_dir / f"viz_{sl_name}__{u_meth}.npz"
                    if npz_p.exists():
                        lbls = _align(y_true, np.load(npz_p)["kmeans"])
                    else:
                        lbls = gal_npz[f"{tag}__{m_key}__kmeans"]
                    f1_m, ari_m = _ws_metric(sl_name, u_meth)
                    sc_s = f"F1={f1_m:.2f}, ARI={ari_m:.2f}"
                    sub_t = f"{m_title}\n{sc_s}" if r_idx == 0 else sc_s
                ax.scatter(
                    coords[:, 0],
                    coords[:, 1],
                    c=[ws_pal[int(v) % len(ws_pal)] for v in lbls],
                    s=0.055,
                    linewidths=0,
                    rasterized=True,
                )
                if m_key in ("GT", "REALM"):
                    ax.add_patch(
                        patches.Rectangle(
                            (rx0, ry0),
                            rx1 - rx0,
                            ry1 - ry0,
                            linewidth=0.65,
                            edgecolor=INK,
                            facecolor="none",
                            linestyle="--",
                        )
                    )
                ax.invert_yaxis()
                ax.set_aspect("equal", adjustable="box")
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                ax.set_title(
                    sub_t,
                    fontsize=5.7,
                    color=BLUE_MAIN if m_key == "REALM" else INK,
                    fontweight="bold" if m_key == "REALM" else "normal",
                    pad=2.2,
                )
                if c_idx == 0:
                    ax.set_ylabel(r_lbl, fontsize=5.8, fontweight="bold", labelpad=3)
            if add_leg:
                fig.subplots_adjust(bottom=0.18)
                hs = [
                    plt.Line2D(
                        [0],
                        [0],
                        marker="o",
                        color="w",
                        markerfacecolor=ws_pal[i % len(ws_pal)],
                        markersize=2.8,
                        label=_short_xenium(doms[i]),
                    )
                    for i in range(len(doms))
                ]
                fig.legend(
                    handles=hs,
                    frameon=False,
                    loc="lower center",
                    bbox_to_anchor=(0.51, -0.01),
                    ncol=9,
                    fontsize=5.55,
                    handletextpad=0.10,
                    columnspacing=0.34,
                    labelspacing=0.16,
                )
            row_paths.append(save_panel(fig, tmp / f"fs1_{r_idx}.pdf"))

        for r_idx, (tag, s_name, r_lbl, add_leg) in enumerate(
            [
                (
                    "xenium_rep1_roi",
                    "xenium_rep1_roi",
                    "Xenium Rep1 ROI\n(5,975, $K$=11)",
                    False,
                ),
                (
                    "xenium_rep2_roi",
                    "xenium_rep2_roi",
                    "Xenium Rep2 ROI\n(4,787, $K$=12)",
                    True,
                ),
            ]
        ):
            coords = gal_npz[f"{tag}__coords"]
            y_true = gal_npz[f"{tag}__y_true"]
            doms = gal_meta[f"{tag}__domains"]
            fig, axes = plt.subplots(
                1,
                6,
                figsize=(7.4, 1.26 if not add_leg else 1.40),
                gridspec_kw={"wspace": 0.04},
            )
            for c_idx, (m_key, m_title, u_meth) in enumerate(cols):
                ax = axes[c_idx]
                if m_key == "GT":
                    lbls = y_true
                    sub_t = "Ground Truth"
                else:
                    k_fix = f"{tag}__{m_key}__pred"
                    lbls = s3_fix[k_fix] if k_fix in s3_fix else gal_npz[k_fix]
                    f1_m, ari_m = _roi_metric(s_name, u_meth)
                    sc_s = f"F1={f1_m:.2f}, ARI={ari_m:.2f}"
                    sub_t = f"{m_title}\n{sc_s}" if r_idx == 0 else sc_s
                ax.scatter(
                    coords[:, 0],
                    coords[:, 1],
                    c=[roi_pal[int(v) % len(roi_pal)] for v in lbls],
                    s=0.55,
                    alpha=0.9,
                    linewidths=0,
                    rasterized=True,
                )
                ax.invert_yaxis()
                ax.set_aspect("equal", adjustable="box")
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                ax.set_title(
                    sub_t,
                    fontsize=5.7,
                    color=BLUE_MAIN if m_key == "REALM" else INK,
                    fontweight="bold" if m_key == "REALM" else "normal",
                    pad=2.2,
                )
                if c_idx == 0:
                    ax.set_ylabel(r_lbl, fontsize=5.8, fontweight="bold", labelpad=3)
            if add_leg:
                fig.subplots_adjust(bottom=0.18)
                hs = [
                    plt.Line2D(
                        [0],
                        [0],
                        marker="o",
                        color="w",
                        markerfacecolor=roi_pal[i % len(roi_pal)],
                        markersize=2.8,
                        label=_short_xenium(doms[i]),
                    )
                    for i in range(len(doms))
                ]
                fig.legend(
                    handles=hs,
                    frameon=False,
                    loc="lower center",
                    bbox_to_anchor=(0.51, -0.01),
                    ncol=6,
                    fontsize=5.55,
                    handletextpad=0.12,
                    columnspacing=0.45,
                    labelspacing=0.16,
                )
            row_paths.append(save_panel(fig, tmp / f"fs1_r{r_idx}.pdf"))

        x_left, x_right = 5.5, 180.5
        w_full = x_right - x_left
        hs_mm = [w_full * measure_aspect(p) for p in row_paths]
        m_top, m_bot, gap = 2.2, 2.0, 3.2
        total_h = math.ceil(m_top + sum(hs_mm) + gap * 3 + m_bot)
        ys = []
        cur = total_h - m_top
        for h_i in hs_mm:
            ys.append(cur)
            cur -= h_i + gap

        assemble_pdf_figure(
            stem="figS4",
            page=(183.0, float(total_h)),
            panels=[
                PdfPanel(
                    "a",
                    x_left,
                    ys[0],
                    w_full,
                    row_paths[0],
                    label_x=x_left - 3.6,
                    label_y=ys[0],
                ),
                PdfPanel(
                    "b",
                    x_left,
                    ys[1],
                    w_full,
                    row_paths[1],
                    label_x=x_left - 3.6,
                    label_y=ys[1],
                ),
                PdfPanel(
                    "c",
                    x_left,
                    ys[2],
                    w_full,
                    row_paths[2],
                    label_x=x_left - 3.6,
                    label_y=ys[2],
                ),
                PdfPanel(
                    "d",
                    x_left,
                    ys[3],
                    w_full,
                    row_paths[3],
                    label_x=x_left - 3.6,
                    label_y=ys[3],
                ),
            ],
            out_dir=out_dir,
        )


def main() -> None:
    setup_arial()
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
    build_fig_s4(Path(os.environ.get("REALM_OUT_DIR", str(ROOT / "results"))), out_dir)


if __name__ == "__main__":
    main()
