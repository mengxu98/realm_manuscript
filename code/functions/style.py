import csv
import re
from pathlib import Path
from typing import Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

from pdf_assembly import crop_pdf_tight


BLUE_MAIN = "#2E6B9E"
BLUE_LIGHT = "#84B5D9"
NAVY = "#1F3F5E"
INK = "#162739"
AXIS_COLOR = "#354961"
MUTED = "#687684"
GRID = "#E4EAF0"
ORANGE = "#D4844A"
TEAL = "#4A9A82"
TEAL_LIGHT = "#9CCEC0"
PURPLE = "#7E70B3"
AMBER = "#DCA250"
GRAY_DARK = "#637280"
GRAY_MID = "#95A2AE"
GRAY_LIGHT = "#C7D0D8"
RED = "#BD4F56"

MYELOID_UMAP_PAL = {
    "Erythroid": "#D87A61",
    "MEP": "#E6B86A",
    "Megakaryocyte": "#C97AA6",
    "GMP": "#8C7BB8",
    "Monocyte": "#4B83B8",
    "Neutrophil": "#52A68C",
    "Baso / DC": "#7A8B99",
}

PBMC_UMAP_PAL = [
    "#4B83B8",
    "#D87A61",
    "#52A68C",
    "#8C7BB8",
    "#C97AA6",
    "#E6B86A",
    "#5BB5C8",
    "#7A8B99",
]


def setup_arial() -> None:
    for fdir in (Path.home() / ".local" / "share" / "fonts", Path("/System/Library/Fonts/Supplemental")):
        if fdir.is_dir():
            for fname in ("Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf", "Arial Bold Italic.ttf"):
                fp = fdir / fname
                if fp.is_file():
                    fm.fontManager.addfont(str(fp))
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.edgecolor": AXIS_COLOR,
        "font.size": 7.2,
        "axes.titlesize": 7.4,
        "axes.labelsize": 6.9,
        "xtick.labelsize": 6.3,
        "ytick.labelsize": 6.3,
        "legend.fontsize": 5.8,
        "axes.linewidth": 0.55,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.pad": 2.2,
        "ytick.major.pad": 2.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": GRID,
        "grid.linewidth": 0.40,
    })


def _visible_ticks(ticks: np.ndarray, lo: float, hi: float, is_log: bool) -> np.ndarray:
    a, b = (lo, hi) if lo <= hi else (hi, lo)
    if is_log:
        mask = (ticks > 0) & (ticks >= a * (1.0 - 1e-6)) & (ticks <= b * (1.0 + 1e-6))
    else:
        eps = 1e-6 * max(abs(b - a), 1.0)
        mask = (ticks >= a - eps) & (ticks <= b + eps)
    return ticks[mask]


_NUM_TICK_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?(?:[%kKmM])?$")


def _is_numeric_labels(tick_labels) -> bool:
    texts = [t.get_text().strip() for t in tick_labels if t.get_text().strip()]
    if len(texts) < 2:
        return False
    cleaned = [s.replace("\u2212", "-").replace("\u2013", "-").replace("$", "") for s in texts]
    matched = sum(1 for s in cleaned if _NUM_TICK_RE.match(s))
    return matched == len(cleaned)


def apply_multicsn_axes(fig) -> None:
    fig.canvas.draw()
    for ax in fig.axes:
        if getattr(ax, "_colorbar", None) is not None or ax.get_label() == "<colorbar>":
            continue
        if ax.spines["top"].get_visible() and ax.spines["right"].get_visible():
            continue

        if ax.yaxis.get_ticks_position() == "right" and not ax.xaxis.get_visible():
            ax.spines["top"].set_visible(False)
            ax.spines["bottom"].set_visible(False)
            ax.spines["left"].set_visible(False)
            ax.spines["right"].set_visible(True)
            ax.spines["right"].set_linewidth(0.55)
            rticks = _visible_ticks(np.asarray(ax.get_yticks(), dtype=float), *ax.get_ylim(), ax.get_yscale() == "log")
            if len(rticks) >= 2:
                ax.spines["right"].set_bounds(float(rticks[0]), float(rticks[-1]))
            ax.tick_params(axis="y", which="major", length=2.2, width=0.55, pad=2.2)
            ax.tick_params(axis="y", which="minor", length=0)
            continue

        if not ax.spines["bottom"].get_visible() and not ax.spines["left"].get_visible() and not ax.spines["right"].get_visible():
            continue

        x_vis = ax.spines["bottom"].get_visible()
        y_vis = ax.spines["left"].get_visible()
        x_num = _is_numeric_labels(ax.get_xticklabels()) if x_vis else False
        y_num = _is_numeric_labels(ax.get_yticklabels()) if y_vis else False
        has_x_lbls = any(t.get_text().strip() for t in ax.get_xticklabels())
        has_y_lbls = any(t.get_text().strip() for t in ax.get_yticklabels())

        if x_vis and y_vis and has_x_lbls and has_y_lbls and (not x_num) and (not y_num):
            ax.spines["bottom"].set_visible(False)
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="both", which="both", length=0, pad=2.5)
            continue

        if x_vis:
            ax.spines["bottom"].set_color(AXIS_COLOR)
            ax.spines["bottom"].set_linewidth(0.55)
            if x_num:
                xticks = _visible_ticks(np.asarray(ax.get_xticks(), dtype=float), *ax.get_xlim(), ax.get_xscale() == "log")
                if len(xticks) >= 2:
                    ax.spines["bottom"].set_bounds(float(xticks[0]), float(xticks[-1]))
                ax.tick_params(axis="x", which="major", color=AXIS_COLOR, length=2.2, width=0.55, pad=2.2)
                if ax.get_xscale() == "log":
                    ax.tick_params(axis="x", which="minor", length=0)
            elif has_x_lbls:
                ax.tick_params(axis="x", which="major", color=AXIS_COLOR, length=0, pad=2.6)
            else:
                xticks = _visible_ticks(np.asarray(ax.get_xticks(), dtype=float), *ax.get_xlim(), ax.get_xscale() == "log")
                if len(xticks) >= 2:
                    ax.spines["bottom"].set_bounds(float(xticks[0]), float(xticks[-1]))
                ax.tick_params(axis="x", which="major", color=AXIS_COLOR, length=2.2, width=0.55, pad=2.2)

        if y_vis:
            if has_y_lbls and not y_num:
                ax.spines["left"].set_visible(False)
                ax.tick_params(axis="y", which="both", length=0, pad=2.6)
            else:
                yticks = _visible_ticks(np.asarray(ax.get_yticks(), dtype=float), *ax.get_ylim(), ax.get_yscale() == "log")
                if len(yticks) >= 2:
                    ax.spines["left"].set_bounds(float(yticks[0]), float(yticks[-1]))
                if ax.yaxis.label.get_color() in (INK, "black", "#24323D", "#162739", (0.0, 0.0, 0.0, 1.0)):
                    ax.spines["left"].set_color(AXIS_COLOR)
                    ax.tick_params(axis="y", which="major", color=AXIS_COLOR, length=2.2, width=0.55, pad=2.2)
                else:
                    ax.tick_params(axis="y", which="major", length=2.2, width=0.55, pad=2.2)
                if ax.get_yscale() == "log":
                    ax.tick_params(axis="y", which="minor", length=0)
                ax.spines["left"].set_linewidth(0.55)

        if ax.spines["right"].get_visible():
            rticks = _visible_ticks(np.asarray(ax.get_yticks(), dtype=float), *ax.get_ylim(), ax.get_yscale() == "log")
            if len(rticks) >= 2:
                ax.spines["right"].set_bounds(float(rticks[0]), float(rticks[-1]))
            ax.spines["right"].set_linewidth(0.55)
            ax.tick_params(axis="y", which="major", length=2.2, width=0.55, pad=2.2)
            if ax.get_yscale() == "log":
                ax.tick_params(axis="y", which="minor", length=0)


def read_tsv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def save_panel(fig, path: Path) -> Path:
    apply_multicsn_axes(fig)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.025, facecolor="white")
    plt.close(fig)
    return crop_pdf_tight(path, margins="1 1 1 1")


def lineage_group(state: str) -> str:
    if "Ery" in state:
        return "Erythroid"
    if "MEP" in state:
        return "MEP"
    if "Mk" in state:
        return "Megakaryocyte"
    if "GMP" in state:
        return "GMP"
    if "Mo" in state:
        return "Monocyte"
    if "Neu" in state:
        return "Neutrophil"
    return "Baso / DC"


def set_square_umap(ax, coords: np.ndarray, pad: float = 0.08) -> None:
    xmin, xmax = float(coords[:, 0].min()), float(coords[:, 0].max())
    ymin, ymax = float(coords[:, 1].min()), float(coords[:, 1].max())
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    half = 0.5 * max(xmax - xmin, ymax - ymin) * (1.0 + pad)
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_aspect("equal", adjustable="box")


def style_umap_corner_axes(
    ax,
    x_label: str = "UMAP 1",
    y_label: str = "UMAP 2",
    show_y: bool = True,
    frac: float = 0.18,
    fontsize: float = 5.4,
) -> None:
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    x0, y0 = 0.0, 0.0
    lw = 0.65
    ax.plot(
        [x0, x0, x0 + frac * 0.84],
        [y0 + frac * 0.84, y0, y0],
        transform=ax.transAxes,
        color=AXIS_COLOR,
        linewidth=lw,
        solid_joinstyle="miter",
        solid_capstyle="butt",
        clip_on=False,
    )
    ax.annotate(
        "",
        xy=(x0 + frac, y0),
        xytext=(x0 + frac * 0.62, y0),
        xycoords="axes fraction",
        arrowprops={"arrowstyle": "-|>", "color": AXIS_COLOR, "lw": lw, "mutation_scale": 4.8, "shrinkA": 0, "shrinkB": 0},
        clip_on=False,
    )
    ax.annotate(
        "",
        xy=(x0, y0 + frac),
        xytext=(x0, y0 + frac * 0.62),
        xycoords="axes fraction",
        arrowprops={"arrowstyle": "-|>", "color": AXIS_COLOR, "lw": lw, "mutation_scale": 4.8, "shrinkA": 0, "shrinkB": 0},
        clip_on=False,
    )
    ax.text(x0, y0 - 0.040, x_label, transform=ax.transAxes, ha="left", va="top", fontsize=fontsize, color=INK)
    if show_y:
        ax.text(x0 - 0.044, y0 + 0.5 * frac, y_label, transform=ax.transAxes, ha="right", va="center", rotation=90, fontsize=fontsize, color=INK)
