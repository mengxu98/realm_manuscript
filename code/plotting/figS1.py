import os
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "functions"))

from partitions import PartitionMaps, HER2, DLPFC
from thisplot import PdfPanel, assemble_pdf_figure, measure_aspect
from style import (
    BLUE_MAIN,
    COHORT_COLORS,
    GRAY_LIGHT,
    INK,
    METHOD_COLORS,
    TEAL,
    save_panel,
    setup_arial,
)


def _crop_resize(
    im: Image.Image, coords: np.ndarray, pad_frac: float, max_px: int = 520
) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
    w, h = im.size
    span = max(float(np.ptp(coords[:, 0])), float(np.ptp(coords[:, 1])))
    pad = pad_frac * span
    x0 = max(0, int(math.floor(coords[:, 0].min() - pad)))
    x1 = min(w, int(math.ceil(coords[:, 0].max() + pad)))
    y0 = max(0, int(math.floor(coords[:, 1].min() - pad)))
    y1 = min(h, int(math.ceil(coords[:, 1].max() + pad)))
    crop = im.crop((x0, y0, x1, y1))
    cw, ch = crop.size
    scale = min(1.0, max_px / float(max(cw, ch)))
    if scale < 1.0:
        crop = crop.resize(
            (max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))),
            Image.LANCZOS,
        )
    return np.asarray(crop), (float(x0), float(x1), float(y1), float(y0))


def _load_her2_crop(
    hist_dir: Path, sid: str, raw_coords: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float, float]]:
    sl = sid.lower()
    sel = pd.read_table(hist_dir / f"her2_{sl}_selection.tsv").dropna(
        subset=["x", "y", "pixel_x", "pixel_y"]
    )
    lbl = pd.read_table(hist_dir / f"her2_{sl}_labeled_coordinates.tsv").dropna(
        subset=["x", "y", "pixel_x", "pixel_y"]
    )
    sel["key"] = (
        sel["x"].round().astype(int).astype(str)
        + "_"
        + sel["y"].round().astype(int).astype(str)
    )
    lbl["key"] = (
        lbl["x"].round().astype(int).astype(str)
        + "_"
        + lbl["y"].round().astype(int).astype(str)
    )
    m = lbl.merge(sel, on="key", suffixes=("_lbl", "_sel"))
    A = np.column_stack(
        [m["pixel_x_lbl"].to_numpy(), m["pixel_y_lbl"].to_numpy(), np.ones(len(m))]
    )
    bx, _, _, _ = np.linalg.lstsq(A, m["pixel_x_sel"].to_numpy(), rcond=None)
    by, _, _, _ = np.linalg.lstsq(A, m["pixel_y_sel"].to_numpy(), rcond=None)
    Ac = np.column_stack([raw_coords[:, 0], raw_coords[:, 1], np.ones(len(raw_coords))])
    coords = np.column_stack([Ac @ bx, Ac @ by])
    im = Image.open(hist_dir / f"her2_{sl}_raw.jpg").convert("RGB")
    arr, ext = _crop_resize(im, coords, pad_frac=0.05)
    return arr, coords, ext


def _load_dlpfc_crop(
    hist_dir: Path, sid: str, raw_coords: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float, float]]:
    sf = float(
        json.loads((hist_dir / f"dlpfc_{sid}_scalefactors.json").read_text())[
            "tissue_hires_scalef"
        ]
    )
    coords = raw_coords * sf
    im = Image.open(hist_dir / f"dlpfc_{sid}_hires.png").convert("RGB")
    arr, ext = _crop_resize(im, coords, pad_frac=0.04)
    return arr, coords, ext


def build_figs3(res_root: Path, out_dir: Path) -> None:
    hist_dir = res_root / "mechanism_biology" / "histology"
    maps = PartitionMaps(res_root)
    all_g5 = pd.read_table(maps.path / "scores.tsv")
    her2_all_doms = list(HER2)
    dlpfc_all_doms = list(DLPFC)

    with tempfile.TemporaryDirectory(prefix="realm_figs5_") as td:
        tmp = Path(td)

        h_slices = [
            ("her2st_G2", "G2", "HER2 G2\n(402, $K$=6)"),
            ("her2st_C1", "C1", "HER2 C1\n(165, $K$=3)"),
            ("her2st_A1", "A1", "HER2 A1\n(340, $K$=5)"),
            ("her2st_B1", "B1", "HER2 B1\n(268, $K$=4)"),
        ]
        h_cols = [
            ("HE", "H&E"),
            ("GT", "Ground Truth"),
            ("CellCharter", "CellCharter"),
            ("GraphPCA", "GraphPCA"),
            ("Fixed_graph", "Fixed graph"),
            ("REALM", "REALM"),
        ]
        fig, axes = plt.subplots(
            4, 6, figsize=(7.4, 3.71), gridspec_kw={"wspace": 0.035, "hspace": 0.31}
        )
        for r_idx, (tag, sid, r_lbl) in enumerate(h_slices):
            img_arr, coords, (x0, x1, y1, y0) = _load_her2_crop(
                hist_dir, sid, maps.coords(tag)
            )
            for c_idx, (m_key, m_title) in enumerate(h_cols):
                ax = axes[r_idx, c_idx]
                if m_key == "HE":
                    ax.imshow(
                        img_arr, extent=(x0, x1, y1, y0), interpolation="bilinear"
                    )
                    sub_t = m_title if r_idx == 0 else ""
                    for sp in ax.spines.values():
                        sp.set_visible(True)
                        sp.set_edgecolor("#CBD5E1")
                        sp.set_linewidth(0.45)
                else:
                    result = maps.draw(ax, tag, "exact_leiden", m_key, 5, coords)
                    if result is None:
                        sub_t = m_title if r_idx == 0 else ""
                    else:
                        score = f"F1={result.macro:.3f}"
                        sub_t = f"{m_title}\n{score}" if r_idx == 0 else score
                    for sp in ax.spines.values():
                        sp.set_visible(False)
                ax.set_xlim(x0, x1)
                ax.set_ylim(y1, y0)
                ax.set_aspect("equal", adjustable="box")
                ax.set_xticks([])
                ax.set_yticks([])
                tcol = (
                    BLUE_MAIN
                    if m_key == "REALM"
                    else (TEAL if m_key == "Fixed_graph" else INK)
                )
                if sub_t:
                    ax.set_title(
                        sub_t,
                        fontsize=5.6,
                        color=tcol,
                        fontweight="bold"
                        if m_key in ("REALM", "Fixed_graph")
                        else "normal",
                        pad=1.6,
                    )
                if c_idx == 0:
                    ax.set_ylabel(
                        r_lbl + "\nTarget-K Leiden",
                        fontsize=5.6,
                        fontweight="bold",
                        labelpad=2.8,
                    )
        fig.subplots_adjust(bottom=0.065)
        h_leg = [
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=HER2[d],
                markersize=2.9,
                label=d,
            )
            for d in her2_all_doms
        ]
        fig.legend(
            handles=h_leg,
            frameon=False,
            loc="lower center",
            bbox_to_anchor=(0.51, -0.01),
            ncol=6,
            fontsize=5.4,
            handletextpad=0.14,
            columnspacing=0.52,
        )
        p_a = save_panel(fig, tmp / "fs3a.pdf")

        d_slices = [
            ("maynard_dlpfc_151670", "151670", "DLPFC 151670\n(Br5595, $K$=5)"),
            ("maynard_dlpfc_151675", "151675", "DLPFC 151675\n(Br8100, $K$=7)"),
        ]
        d_cols = [
            ("HE", "H&E"),
            ("GT", "Ground Truth"),
            ("GraphPCA", "GraphPCA"),
            ("BANKSY_0.2", "BANKSY (0.2)"),
            ("CellCharter", "CellCharter"),
            ("Initial", "Initial ($t$ = 0)"),
            ("REALM", "REALM"),
        ]
        fig, axes = plt.subplots(
            2, 7, figsize=(7.4, 2.11), gridspec_kw={"wspace": 0.035, "hspace": 0.31}
        )
        for r_idx, (tag, sid, r_lbl) in enumerate(d_slices):
            img_arr, coords, (x0, x1, y1, y0) = _load_dlpfc_crop(
                hist_dir, sid, maps.coords(tag)
            )
            for c_idx, (m_key, m_title) in enumerate(d_cols):
                ax = axes[r_idx, c_idx]
                if m_key == "HE":
                    ax.imshow(
                        img_arr, extent=(x0, x1, y1, y0), interpolation="bilinear"
                    )
                    sub_t = m_title if r_idx == 0 else ""
                    for sp in ax.spines.values():
                        sp.set_visible(True)
                        sp.set_edgecolor("#CBD5E1")
                        sp.set_linewidth(0.45)
                else:
                    result = maps.draw(ax, tag, "gmm_oracle_k", m_key, 0.85, coords)
                    if result is None:
                        sub_t = m_title if r_idx == 0 else ""
                    else:
                        score = f"F1={result.macro:.3f}"
                        sub_t = f"{m_title}\n{score}" if r_idx == 0 else score
                    for sp in ax.spines.values():
                        sp.set_visible(False)
                ax.set_xlim(x0, x1)
                ax.set_ylim(y1, y0)
                ax.set_aspect("equal", adjustable="box")
                ax.set_xticks([])
                ax.set_yticks([])
                if sub_t:
                    ax.set_title(
                        sub_t,
                        fontsize=5.6,
                        color=BLUE_MAIN if m_key == "REALM" else INK,
                        fontweight="bold" if m_key == "REALM" else "normal",
                        pad=1.6,
                    )
                if c_idx == 0:
                    ax.set_ylabel(
                        r_lbl + "\nGMM, known K",
                        fontsize=5.6,
                        fontweight="bold",
                        labelpad=2.8,
                    )
        fig.subplots_adjust(bottom=0.095)
        d_leg = [
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=DLPFC[d],
                markersize=2.9,
                label=d,
            )
            for d in dlpfc_all_doms
        ]
        fig.legend(
            handles=d_leg,
            frameon=False,
            loc="lower center",
            bbox_to_anchor=(0.51, -0.01),
            ncol=7,
            fontsize=5.4,
            handletextpad=0.12,
            columnspacing=0.60,
        )
        p_b = save_panel(fig, tmp / "fs3b.pdf")

        tier2_donors = [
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
        m_ord = [
            "REALM",
            "Initial",
            "GraphPCA",
            "STAGATE",
            "GraphST",
            "SEDR",
            "CellCharter",
            "BANKSY_0.2",
            "Tessera",
        ]
        m_lbl = [
            "REALM",
            "Initial",
            "GraphPCA",
            "STAGATE",
            "GraphST",
            "SEDR",
            "CellCharter",
            "BANKSY (0.2)",
            "Tessera",
        ]

        def _donor_means(head: str, metric: str) -> Dict[str, List[float]]:
            sub = all_g5[
                (all_g5["donor"].isin(tier2_donors))
                & (all_g5["protocol"] == head)
                & (all_g5["method"].isin(m_ord))
            ]
            dm_s = (
                sub.groupby(["donor", "sample", "method"])[metric]
                .mean()
                .groupby(["donor", "method"])
                .mean()
            )
            out: Dict[str, List[float]] = {}
            for m in m_ord:
                out[m] = [
                    float(dm_s.loc[(d, m)])
                    for d in tier2_donors
                    if (d, m) in dm_s.index
                ]
            return out

        rng = np.random.default_rng(7)
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(7.4, 1.78), gridspec_kw={"wspace": 0.16}
        )
        for ax, (head, metric, ylab, ttl) in zip(
            (ax1, ax2),
            [
                (
                    "auto_leiden",
                    "macro",
                    "Donor Macro-F1",
                    "Non-cal. 10 donors (Auto Leiden)",
                ),
                (
                    "gmm_oracle_k",
                    "macro",
                    "Donor Macro-F1",
                    "Non-cal. 10 donors (known-$K$ GMM)",
                ),
            ],
        ):
            dm = _donor_means(head, metric)
            xs = np.arange(len(m_ord))
            means = [float(np.mean(dm[m])) for m in m_ord]
            cols_b = [
                METHOD_COLORS["REALM"]
                if m == "REALM"
                else (METHOD_COLORS["Initial"] if m == "Initial" else GRAY_LIGHT)
                for m in m_ord
            ]
            ax.bar(
                xs,
                means,
                width=0.56,
                color=cols_b,
                edgecolor="none",
                linewidth=0,
                alpha=0.86,
                zorder=2,
            )
            for idx, m in enumerate(m_ord):
                vals = dm[m]
                jit = rng.uniform(-0.14, 0.14, size=len(vals))
                pt_c = [
                    COHORT_COLORS["DLPFC"]
                    if d.startswith("Br")
                    else COHORT_COLORS["HER2st"]
                    for d in tier2_donors[: len(vals)]
                ]
                ax.scatter(
                    idx + jit,
                    vals,
                    c=pt_c,
                    s=9.5,
                    alpha=0.75,
                    linewidths=0.35,
                    edgecolors="white",
                    zorder=4,
                )
            ax.set_xticks(xs)
            ax.set_xticklabels(m_lbl, rotation=22, ha="right", fontsize=5.5)
            ax.get_xticklabels()[0].set_fontweight("bold")
            ax.get_xticklabels()[0].set_color(BLUE_MAIN)
            ax.set_ylabel(ylab, fontsize=6.2)
            ax.set_title(ttl, fontsize=6.5, pad=5)
            ax.grid(axis="y", linestyle="-", alpha=0.8)
            ax.set_axisbelow(True)
        ax1.set_ylim(0.0, 0.78)
        ax1.set_yticks([0.0, 0.2, 0.4, 0.6])
        ax2.set_ylim(0.0, 0.78)
        ax2.set_yticks([0.0, 0.2, 0.4, 0.6])
        fig.subplots_adjust(bottom=0.28)
        leg_c = [
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=COHORT_COLORS["HER2st"],
                markersize=2.9,
                label="HER2st (8 patients)",
            ),
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=COHORT_COLORS["DLPFC"],
                markersize=2.9,
                label="DLPFC (2 donors)",
            ),
        ]
        fig.legend(
            handles=leg_c,
            frameon=False,
            loc="lower center",
            bbox_to_anchor=(0.51, -0.02),
            ncol=2,
            fontsize=5.4,
            handletextpad=0.14,
            columnspacing=0.95,
        )
        p_c = save_panel(fig, tmp / "fs3c.pdf")

        x_left, x_right = 5.5, 180.5
        w_full = x_right - x_left
        h_a = w_full * measure_aspect(p_a)
        h_b = w_full * measure_aspect(p_b)
        h_c = w_full * measure_aspect(p_c)
        m_top, m_bot, gap = 2.0, 1.8, 2.6
        total_h = math.ceil(m_top + h_a + gap + h_b + gap + h_c + m_bot)
        y1 = total_h - m_top
        y2 = y1 - h_a - gap
        y3 = y2 - h_b - gap

        assemble_pdf_figure(
            stem="figS1",
            page=(183.0, float(total_h)),
            panels=[
                PdfPanel(
                    "a", x_left, y1, w_full, p_a, label_x=x_left - 3.6, label_y=y1
                ),
                PdfPanel(
                    "b", x_left, y2, w_full, p_b, label_x=x_left - 3.6, label_y=y2
                ),
                PdfPanel(
                    "c", x_left, y3, w_full, p_c, label_x=x_left - 3.6, label_y=y3
                ),
            ],
            out_dir=out_dir,
        )


def main() -> None:
    setup_arial()
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
    build_figs3(Path(os.environ.get("REALM_OUT_DIR", str(ROOT / "results"))), out_dir)


if __name__ == "__main__":
    main()
