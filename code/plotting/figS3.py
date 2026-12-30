import os
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "functions"))

from partitions import PartitionMaps, MOUSE, STAR
from thisplot import PdfPanel, assemble_pdf_figure, measure_aspect
from style import BLUE_MAIN, INK, TEAL, save_panel, setup_arial


def _load_visium_crop(
    hist_dir: Path,
    img_name: str,
    sf_name: str,
    raw_coords: np.ndarray,
    max_px: int = 560,
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float, float]]:
    sf = float(json.loads((hist_dir / sf_name).read_text())["tissue_hires_scalef"])
    coords = raw_coords * sf
    im = Image.open(hist_dir / img_name).convert("RGB")
    w, h = im.size
    span = max(float(np.ptp(coords[:, 0])), float(np.ptp(coords[:, 1])))
    pad = 0.04 * span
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
    return np.asarray(crop), coords, (float(x0), float(x1), float(y1), float(y0))


def build_fig_s5(res_root: Path, out_dir: Path) -> None:
    hist_dir = res_root / "mechanism_biology" / "histology"
    maps = PartitionMaps(res_root)
    mel = "melanoma_thrane"
    mel_pal = maps.colors(mel)
    st_pal = maps.colors(STAR)

    with tempfile.TemporaryDirectory(prefix="realm_figs7_") as td:
        tmp = Path(td)
        row_paths: List[Path] = []

        mba_img, mba_c, mba_ext = _load_visium_crop(
            hist_dir,
            "mouse_brain_hires.png",
            "mouse_brain_scalefactors.json",
            maps.coords(MOUSE),
        )
        mx0, mx1, my1, my0 = mba_ext
        mba_cols = [
            ("HE", "H&E"),
            ("GT", "Ground Truth"),
            ("GraphPCA", "GraphPCA"),
            ("BANKSY_0.2", "BANKSY (0.2)"),
            ("CellCharter", "CellCharter"),
            ("Initial", "Initial ($t$ = 0)"),
            ("REALM", "REALM"),
        ]
        fig, axes = plt.subplots(
            1, 7, figsize=(7.4, 1.24), gridspec_kw={"wspace": 0.035}
        )
        for idx, (m_key, m_title) in enumerate(mba_cols):
            ax = axes[idx]
            if m_key == "HE":
                ax.imshow(
                    mba_img, extent=(mx0, mx1, my1, my0), interpolation="bilinear"
                )
                sub_t = m_title
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_edgecolor("#CBD5E1")
                    sp.set_linewidth(0.45)
            else:
                result = maps.draw(ax, MOUSE, "exact_leiden", m_key, 0.95, mba_c)
                sub_t = (
                    m_title
                    if result is None
                    else f"{m_title}\nF1={result.macro:.3f}, ARI={result.ari:.3f}"
                )
                for sp in ax.spines.values():
                    sp.set_visible(False)
            ax.set_xlim(mx0, mx1)
            ax.set_ylim(my1, my0)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(
                sub_t,
                fontsize=5.4,
                color=BLUE_MAIN if m_key == "REALM" else INK,
                fontweight="bold" if m_key == "REALM" else "normal",
                pad=2.0,
            )
            if idx == 0:
                ax.set_ylabel(
                    "Mouse brain ant.\n(2,695, $K$=52)\nTarget-K Leiden",
                    fontsize=5.6,
                    fontweight="bold",
                    labelpad=2.8,
                )
        row_paths.append(save_panel(fig, tmp / "fs2a.pdf"))

        mel_doms = maps.domains(mel)
        mel_cols = [
            ("GT", "Ground Truth"),
            ("BANKSY_0.2", "BANKSY (0.2)"),
            ("CellCharter", "CellCharter"),
            ("GraphPCA", "GraphPCA"),
            ("Edge_basis", "Edge + basis"),
            ("REALM", "REALM"),
        ]
        fig, axes = plt.subplots(
            1, 6, figsize=(7.4, 1.40), gridspec_kw={"wspace": 0.04}
        )
        for idx, (m_key, m_title) in enumerate(mel_cols):
            ax = axes[idx]
            result = maps.draw(ax, mel, "exact_leiden", m_key, 8.8)
            sub_t = (
                m_title
                if result is None
                else f"{m_title}\nF1={result.macro:.3f}, ARI={result.ari:.3f}"
            )
            ax.invert_yaxis()
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            tcol = (
                BLUE_MAIN
                if m_key == "REALM"
                else (TEAL if m_key == "Edge_basis" else INK)
            )
            ax.set_title(
                sub_t,
                fontsize=5.6,
                color=tcol,
                fontweight="bold" if m_key in ("REALM", "Edge_basis") else "normal",
                pad=2.2,
            )
            if idx == 0:
                ax.set_ylabel(
                    "Melanoma\n(280, $K$=4)\nTarget-K Leiden",
                    fontsize=5.8,
                    fontweight="bold",
                    labelpad=3,
                )
        fig.subplots_adjust(bottom=0.16)
        mel_h = [
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=mel_pal[i],
                markersize=3.0,
                label=mel_doms[i].replace("_", " "),
            )
            for i in range(len(mel_doms))
        ]
        fig.legend(
            handles=mel_h,
            frameon=False,
            loc="lower center",
            bbox_to_anchor=(0.51, -0.01),
            ncol=4,
            fontsize=5.5,
            handletextpad=0.16,
            columnspacing=0.80,
        )
        row_paths.append(save_panel(fig, tmp / "fs2b.pdf"))

        st_doms = maps.domains(STAR)
        st_cols = [
            ("GT", "Ground Truth"),
            ("BANKSY_0.2", "BANKSY (0.2)"),
            ("CellCharter", "CellCharter"),
            ("GraphPCA", "GraphPCA"),
            ("Initial", "Initial ($t$ = 0)"),
            ("REALM", "REALM"),
        ]
        fig, axes = plt.subplots(
            2, 3, figsize=(7.4, 2.28), gridspec_kw={"wspace": 0.06, "hspace": 0.24}
        )
        for idx, (m_key, m_title) in enumerate(st_cols):
            ax = axes[idx // 3, idx % 3]
            result = maps.draw(ax, STAR, "exact_leiden", m_key, 3.4)
            if result is None:
                sub_t = f"{m_title} (1,207 cells, $K$=7)"
                ax.set_ylabel(
                    "STARmap\nTarget-K Leiden",
                    fontsize=5.8,
                    fontweight="bold",
                    labelpad=3,
                )
            else:
                sub_t = f"{m_title} (F1={result.macro:.3f}, ARI={result.ari:.3f})"
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(
                sub_t,
                fontsize=6.0,
                color=BLUE_MAIN if m_key == "REALM" else INK,
                fontweight="bold" if m_key == "REALM" else "normal",
                pad=2.5,
            )
        fig.subplots_adjust(bottom=0.12)
        st_h = [
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=st_pal[i],
                markersize=3.0,
                label=st_doms[i],
            )
            for i in range(len(st_doms))
        ]
        fig.legend(
            handles=st_h,
            frameon=False,
            loc="lower center",
            bbox_to_anchor=(0.50, -0.01),
            ncol=7,
            fontsize=5.5,
            handletextpad=0.14,
            columnspacing=0.68,
        )
        row_paths.append(save_panel(fig, tmp / "fs2c.pdf"))

        x_left, x_right = 5.5, 180.5
        w_full = x_right - x_left
        hs_mm = [w_full * measure_aspect(p) for p in row_paths]
        m_top, m_bot, gap = 2.0, 1.8, 3.2
        total_h = math.ceil(m_top + sum(hs_mm) + gap * 2 + m_bot)
        y1 = total_h - m_top
        y2 = y1 - hs_mm[0] - gap
        y3 = y2 - hs_mm[1] - gap

        assemble_pdf_figure(
            stem="figS3",
            page=(183.0, float(total_h)),
            panels=[
                PdfPanel(
                    "a",
                    x_left,
                    y1,
                    w_full,
                    row_paths[0],
                    label_x=x_left - 3.6,
                    label_y=y1,
                ),
                PdfPanel(
                    "b",
                    x_left,
                    y2,
                    w_full,
                    row_paths[1],
                    label_x=x_left - 3.6,
                    label_y=y2,
                ),
                PdfPanel(
                    "c",
                    x_left,
                    y3,
                    w_full,
                    row_paths[2],
                    label_x=x_left - 3.6,
                    label_y=y3,
                ),
            ],
            out_dir=out_dir,
        )


def main() -> None:
    setup_arial()
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
    build_fig_s5(Path(os.environ.get("REALM_OUT_DIR", str(ROOT / "results"))), out_dir)


if __name__ == "__main__":
    main()
