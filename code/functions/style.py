import csv
from pathlib import Path
from typing import Dict, List
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import thisplot as tp

from thisplot import crop_pdf_tight


BLUE_MAIN = "#2E6B9E"
BLUE_LIGHT = "#84B5D9"
NAVY = "#1F3F5E"
INK = tp.SLATE["ink"]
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

# Global consistent cohort / dataset palette shared across all main and supplementary figures
COHORT_COLORS: Dict[str, str] = {
    "HER2st": BLUE_MAIN,
    "HBRC1": ORANGE,
    "DLPFC": TEAL,
    "DLPFC_noncal": TEAL,
    "DLPFC_all": "#7CB8A4",
    "XeniumROI": PURPLE,
    "XeniumROI_muted": "#B8AFD4",
    "STARmap": RED,
    "STARmap_muted": "#DCA0A4",
    "MouseBrain": "#8C564B",
    "Melanoma": "#C58B2A",
    "XeniumWS": NAVY,
    "Paul15": "#5C8FA8",
    "PBMC3k": "#8E9BA8",
}

# Global consistent method palette shared across all main and supplementary figures
METHOD_COLORS: Dict[str, str] = {
    "REALM": BLUE_MAIN,
    "Initial": GRAY_DARK,
    "Fixed_v1": ORANGE,
    "GraphPCA": TEAL,
    "BANKSY_0.8": ORANGE,
    "BANKSY_0.2": "#C58B2A",
    "CellCharter": PURPLE,
    "Tessera": "#B85D6A",
    "STAGATE": "#5E7488",
    "GraphST": "#8C6D5A",
    "SEDR": "#7A8B99",
    "PCA": "#94A3B8",
}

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
    tp.configure_style(
        base_size=7.2,
        palette="slate",
        use_stix_math=False,
        dpi=300,
        unicode_minus=False,
        extra_rc={
            "mathtext.default": "it",
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.edgecolor": AXIS_COLOR,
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
            "grid.color": GRID,
            "grid.linewidth": 0.40,
        },
    )


def apply_capped_axes(fig) -> None:
    tp.cap_figure_axes(
        fig,
        palette="slate",
        axis_color=AXIS_COLOR,
        discrete_axis="line",
        hide_discrete_y=True,
        hide_both_discrete=True,
        preserve_colored_y=True,
        axis_linewidth=0.55,
        tick_length=2.2,
        tick_pad=2.2,
    )


def read_tsv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def save_panel(fig, path: Path) -> Path:
    apply_capped_axes(fig)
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
    tp.theme_blank(
        ax,
        add_coord=True,
        xlen_npc=frac,
        ylen_npc=frac,
        xlab=x_label,
        ylab=y_label,
        lab_size=fontsize,
        lwd=0.65,
        show_y=show_y,
        line_color=AXIS_COLOR,
    )
