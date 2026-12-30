import os
import math
import sys
import tempfile
from pathlib import Path
from typing import List
import matplotlib.patches as patches
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "functions"))

from partitions import PartitionMaps
from thisplot import PdfPanel, assemble_pdf_figure, measure_aspect
from style import BLUE_MAIN, INK, save_panel, setup_arial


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
    maps = PartitionMaps(res_root)
    cols = [
        ("GT", "Ground Truth"),
        ("GraphPCA", "GraphPCA"),
        ("BANKSY_0.2", "BANKSY (0.2)"),
        ("CellCharter", "CellCharter"),
        ("Initial", "Initial ($t$ = 0)"),
        ("REALM", "REALM"),
    ]

    with tempfile.TemporaryDirectory(prefix="realm_figs8_") as td:
        tmp = Path(td)
        row_paths: List[Path] = []

        for r_idx, (sl_name, roi_tag, r_lbl, add_leg) in enumerate(
            [
                (
                    "Xenium_Rep1_WS",
                    "xenium_rep1_roi",
                    "Xenium Rep1 WS\n(158,030, $K$=17)",
                    False,
                ),
                (
                    "Xenium_Rep2_WS",
                    "xenium_rep2_roi",
                    "Xenium Rep2 WS\n(114,483, $K$=17)",
                    True,
                ),
            ]
        ):
            doms = maps.domains(sl_name)
            ws_pal = maps.colors(sl_name)
            rc = maps.coords(roi_tag)
            rx0, rx1 = float(rc[:, 0].min()), float(rc[:, 0].max())
            ry0, ry1 = float(rc[:, 1].min()), float(rc[:, 1].max())

            fig, axes = plt.subplots(
                1,
                6,
                figsize=(7.4, 1.24 if not add_leg else 1.38),
                gridspec_kw={"wspace": 0.04},
            )
            for c_idx, (m_key, m_title) in enumerate(cols):
                ax = axes[c_idx]
                result = maps.draw(ax, sl_name, "kmeans_oracle_k", m_key, 0.055)
                if result is None:
                    sub_t = m_title
                else:
                    sc_s = f"F1={result.macro:.3f}, ARI={result.ari:.3f}"
                    sub_t = f"{m_title}\n{sc_s}" if r_idx == 0 else sc_s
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
                    ax.set_ylabel(
                        r_lbl + "\n$k$-means",
                        fontsize=5.8,
                        fontweight="bold",
                        labelpad=3,
                    )
            if add_leg:
                fig.subplots_adjust(bottom=0.18)
                hs = [
                    plt.Line2D(
                        [0],
                        [0],
                        marker="o",
                        color="w",
                        markerfacecolor=ws_pal[i],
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

        for r_idx, (s_name, r_lbl, add_leg) in enumerate(
            [
                (
                    "xenium_rep1_roi",
                    "Xenium Rep1 ROI\n(5,975, $K$=11)",
                    False,
                ),
                (
                    "xenium_rep2_roi",
                    "Xenium Rep2 ROI\n(4,787, $K$=12)",
                    True,
                ),
            ]
        ):
            doms = maps.domains(s_name)
            roi_pal = maps.colors(s_name)
            fig, axes = plt.subplots(
                1,
                6,
                figsize=(7.4, 1.26 if not add_leg else 1.40),
                gridspec_kw={"wspace": 0.04},
            )
            for c_idx, (m_key, m_title) in enumerate(cols):
                ax = axes[c_idx]
                result = maps.draw(ax, s_name, "exact_leiden", m_key, 0.55, alpha=0.9)
                if result is None:
                    sub_t = m_title
                else:
                    sc_s = f"F1={result.macro:.3f}, ARI={result.ari:.3f}"
                    sub_t = f"{m_title}\n{sc_s}" if r_idx == 0 else sc_s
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
                    ax.set_ylabel(
                        r_lbl + "\nTarget-K Leiden",
                        fontsize=5.8,
                        fontweight="bold",
                        labelpad=3,
                    )
            if add_leg:
                fig.subplots_adjust(bottom=0.18)
                hs = [
                    plt.Line2D(
                        [0],
                        [0],
                        marker="o",
                        color="w",
                        markerfacecolor=roi_pal[i],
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
