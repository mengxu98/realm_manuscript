import os
import math
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "functions"))

from pdf_assembly import PdfPanel, assemble_pdf_figure, layout_equal_height_row
from style import BLUE_MAIN, GRID, INK, MUTED, NAVY, save_panel, setup_arial


def build_structure(res_dir: Path, out_dir: Path) -> None:
    setup_arial()
    data = pd.read_table(res_dir.parent / "unified_g5" / "summary_tableS7_structure_g5.tsv")
    names = {
        "Initial": "Initial (t = 0)",
        "PCA": "PCA",
        "GraphPCA": "GraphPCA",
        "BANKSY_0.2": "BANKSY (0.2)",
        "BANKSY_0.8": "BANKSY (0.8)",
        "CellCharter": "CellCharter",
        "Tessera": "Tessera (tile)",
    }
    controls = list(names)

    def draw_track(ax, frame, targets, scale, fmt, xlim, xticks, title, xlabel, show_y):
        ys = np.arange(len(targets))[::-1]
        ax.axvline(0, color=MUTED, lw=0.75, ls="--", zorder=1)
        ax.axhline(len(targets) - 1.5, color="#94A3B8", lw=0.60, ls="--", zorder=1)
        for y, (k, row) in zip(ys, frame.iterrows()):
            c = NAVY if k == "Initial" else BLUE_MAIN
            lo, hi, ch = scale * row.lo, scale * row.hi, scale * row.change
            ax.plot([lo, hi], [y, y], color=c, lw=1.4, solid_capstyle="round", zorder=2)
            ax.scatter(ch, y, s=22, c=c, edgecolors="white", lw=0.55, zorder=3)
            txt = f"{ch:{fmt}} [{lo:{fmt}}, {hi:{fmt}}]"
            ax.text(1.03, y, txt, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=5.0, color=INK)
        ax.set_yticks(ys)
        if show_y:
            ax.set_yticklabels([names[k] for k in targets], fontsize=5.8)
        else:
            ax.set_yticklabels([])
        ax.set_ylim(-0.6, len(targets) - 0.4)
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.set_xlabel(xlabel, fontsize=6.1, labelpad=2.5)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, fontsize=6.7, pad=5)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", linestyle="-", alpha=0.8)
        ax.grid(axis="y", lw=0.4, color=GRID)
        ax.set_axisbelow(True)

    with tempfile.TemporaryDirectory(prefix="realm_figS9_") as td:
        tmp = Path(td)

        fig, ax1 = plt.subplots(figsize=(3.55, 2.05))
        f1 = data[(data.rule == "count") & (data.metric == "split")].set_index("other").loc[controls]
        draw_track(ax1, f1, controls, 1.0, "+.2f", (-0.65, 0.35), [-0.6, -0.3, 0.0, 0.3], "Split entropy (matched K)", "Change in split entropy (nats)", True)
        p_a = save_panel(fig, tmp / "s9_a.pdf")

        fig, ax2 = plt.subplots(figsize=(2.90, 2.05))
        f2 = data[(data.rule == "count") & (data.metric == "false_cut")].set_index("other").loc[controls]
        draw_track(ax2, f2, controls, 100.0, "+.1f", (-42.0, 10.0), [-40, -30, -20, -10, 0, 10], "Within-class cuts (matched K)", "Change in false cuts (pp)", False)
        p_b = save_panel(fig, tmp / "s9_b.pdf")

        h1, [(xa, wa), (xb, wb)] = layout_equal_height_row([p_a, p_b], x_left=5.5, x_right=180.5, gap_col=8.0)
        m_top, m_bot = 2.2, 2.0
        total_h = math.ceil(m_top + h1 + m_bot)
        y1 = total_h - m_top
        out_dir.mkdir(parents=True, exist_ok=True)
        assemble_pdf_figure(
            stem="figS9",
            page=(183.0, float(total_h)),
            panels=[
                PdfPanel("a", xa, y1, wa, p_a, label_x=xa - 3.6, label_y=y1),
                PdfPanel("b", xb, y1, wb, p_b, label_x=xb - 3.6, label_y=y1),
            ],
            out_dir=out_dir,
        )


if __name__ == "__main__":
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
    build_structure(Path(os.environ.get("REALM_OUT_DIR", str(ROOT / "results"))) / "structure", out_dir)
