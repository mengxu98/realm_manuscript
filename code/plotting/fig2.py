import os
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "functions"))

from partitions import PartitionMaps, HB, H1, MOUSE
from thisplot import (
    PdfPanel,
    assemble_pdf_figure,
    layout_equal_height_row,
    measure_aspect,
)
from style import (
    BLUE_MAIN,
    INK,
    METHOD_COLORS,
    save_panel,
    setup_arial,
)


def _load_histology_crops(
    hist_dir: Path,
    maps: PartitionMaps,
    max_px: int = 560,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, Tuple[float, float, float, float]]]:
    out: Dict[
        str, Tuple[np.ndarray, np.ndarray, Tuple[float, float, float, float]]
    ] = {}

    for tag, img_name, sf_name in [
        (HB, "hbrc1_hires.png", "hbrc1_scalefactors.json"),
        (MOUSE, "mouse_brain_hires.png", "mouse_brain_scalefactors.json"),
    ]:
        sf = float(json.loads((hist_dir / sf_name).read_text())["tissue_hires_scalef"])
        coords = maps.coords(tag) * sf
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
        out[tag] = (
            np.asarray(crop),
            coords,
            (float(x0), float(x1), float(y1), float(y0)),
        )

    sel = pd.read_table(hist_dir / "her2_h1_selection.tsv")
    lbl = pd.read_table(hist_dir / "her2_h1_labeled_coordinates.tsv")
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
    c_raw = maps.coords(H1)
    Ac = np.column_stack([c_raw[:, 0], c_raw[:, 1], np.ones(len(c_raw))])
    coords_h1 = np.column_stack([Ac @ bx, Ac @ by])
    im_h1 = Image.open(hist_dir / "her2_h1_raw.jpg").convert("RGB")
    w1, h1 = im_h1.size
    span1 = max(float(np.ptp(coords_h1[:, 0])), float(np.ptp(coords_h1[:, 1])))
    pad1 = 0.045 * span1
    x0 = max(0, int(math.floor(coords_h1[:, 0].min() - pad1)))
    x1 = min(w1, int(math.ceil(coords_h1[:, 0].max() + pad1)))
    y0 = max(0, int(math.floor(coords_h1[:, 1].min() - pad1)))
    y1 = min(h1, int(math.ceil(coords_h1[:, 1].max() + pad1)))
    crop_h1 = im_h1.crop((x0, y0, x1, y1))
    cw, ch = crop_h1.size
    scale = min(1.0, max_px / float(max(cw, ch)))
    if scale < 1.0:
        crop_h1 = crop_h1.resize(
            (max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))),
            Image.LANCZOS,
        )
    out[H1] = (
        np.asarray(crop_h1),
        coords_h1,
        (float(x0), float(x1), float(y1), float(y0)),
    )

    return out


def build_fig2(res_root: Path, out_dir: Path) -> None:
    mech_dir = res_root / "mechanism_biology"
    hist_dir = mech_dir / "histology"
    maps = PartitionMaps(res_root)
    dot_df = pd.read_table(maps.path / "dots.tsv")
    markers = pd.read_table(maps.path / "markers.tsv")
    hist_data = _load_histology_crops(hist_dir, maps)
    cols = [
        ("HE", "H&E"),
        ("GT", "Ground Truth"),
        ("GraphPCA", "GraphPCA"),
        ("GraphST", "GraphST"),
        ("STAGATE", "STAGATE"),
        ("Tessera", "Tessera"),
        ("Initial", "Initial (ablation)"),
        ("REALM", "REALM"),
    ]
    rows = [
        (HB, "a", "HBRC1\n(3,798, $K$=20)", 0.95),
        (H1, "b", "HER2 H1\n(530, $K$=6)", 5.6),
        (MOUSE, "c", "Mouse brain ant.\n(2,695, $K$=52)", 1.05),
    ]

    with tempfile.TemporaryDirectory(prefix="realm_fig2_") as td:
        tmp = Path(td)
        row_paths: List[Path] = []
        for r_idx, (tag, r_let, r_lbl, pt_sz) in enumerate(rows):
            img_arr, coords, extent = hist_data[tag]
            x0, x1, y1, y0 = extent
            dom_names = maps.domains(tag)
            pal = maps.colors(tag)
            n_d = len(dom_names)
            fig_h = 0.95 if tag == H1 else 0.90
            fig, axes = plt.subplots(
                1, 8, figsize=(7.25, fig_h), gridspec_kw={"wspace": 0.024}
            )
            for c_idx, (m_key, m_title) in enumerate(cols):
                ax = axes[c_idx]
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
                    result = maps.draw(
                        ax, tag, "auto_leiden", m_key, pt_sz * 0.88, coords
                    )
                    if result is None:
                        sub_t = m_title if r_idx == 0 else ""
                    else:
                        score = (
                            f"{result.mean_macro:.3f}\u00b1{result.sd_macro:.3f}"
                            f" (K={int(result.k)})"
                        )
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
                        fontsize=5.05,
                        color=BLUE_MAIN if m_key == "REALM" else INK,
                        fontweight="bold" if m_key == "REALM" else "normal",
                        pad=1.8,
                    )
                if c_idx == 6:
                    ax.plot(
                        [-0.03, -0.03],
                        [0.02, 0.98],
                        transform=ax.transAxes,
                        color="#94A3B8",
                        linestyle="--",
                        linewidth=0.6,
                        clip_on=False,
                    )
                if c_idx == 0:
                    ax.set_ylabel(
                        r_lbl + "\nAuto Leiden",
                        fontsize=5.7,
                        fontweight="bold",
                        labelpad=2.5,
                    )

            if tag == H1:
                fig.subplots_adjust(bottom=0.115)
                handles = [
                    plt.Line2D(
                        [0],
                        [0],
                        marker="o",
                        color="w",
                        markerfacecolor=pal[i],
                        markersize=2.9,
                        label=dom_names[i],
                    )
                    for i in range(n_d)
                ]
                fig.legend(
                    handles=handles,
                    frameon=False,
                    loc="lower center",
                    bbox_to_anchor=(0.51, -0.01),
                    ncol=n_d,
                    fontsize=5.2,
                    handletextpad=0.12,
                    columnspacing=0.50,
                )
            row_paths.append(save_panel(fig, tmp / f"f3{r_let}.pdf"))

        fig = plt.figure(figsize=(3.28, 1.48))
        ax = fig.add_axes([0.232, 0.23, 0.575, 0.625])
        genes_ord = [
            "ERBB2",
            "KRT8",
            "KRT18",
            "KRT19",
            "MUC1",
            "FASN",
            "CD74",
            "IGHG1",
            "CD3D",
            "COL1A1",
            "FABP4",
        ]
        genes_present = [g for g in genes_ord if g in set(dot_df["gene"])]
        h1_doms = maps.domains(H1)
        heldout_set = set(dot_df[dot_df["is_hvg"] == 0]["gene"])
        z_lut = {}
        for gn, grp in dot_df.groupby("gene"):
            mu = float(grp["mean_expr"].mean())
            sd = float(grp["mean_expr"].std(ddof=0)) + 1e-12
            for row in grp.itertuples():
                z_lut[(str(row.domain), gn)] = (
                    (float(row.mean_expr) - mu) / sd,
                    float(row.pct_expr),
                )
        doms_avail = [d for d in h1_doms if any((d, g) in z_lut for g in genes_present)]
        xs, ys, szs, cols_c = [], [], [], []
        for yi, dname in enumerate(doms_avail):
            for xi, gn in enumerate(genes_present):
                if (dname, gn) in z_lut:
                    mz, fp = z_lut[(dname, gn)]
                    xs.append(xi)
                    ys.append(yi)
                    szs.append(6.5 + 42.0 * fp)
                    cols_c.append(np.clip(mz, -1.6, 1.6))
        sc = ax.scatter(
            xs,
            ys,
            s=szs,
            c=cols_c,
            cmap="RdBu_r",
            norm=Normalize(-1.6, 1.6),
            edgecolors="#4A5A68",
            linewidths=0.30,
            zorder=3,
        )
        ax.set_xticks(range(len(genes_present)))
        ax.set_xticklabels(
            [f"${g}$*" if g in heldout_set else f"${g}$" for g in genes_present],
            rotation=34,
            ha="right",
            fontsize=5.2,
        )
        ax.set_yticks(range(len(doms_avail)))
        ax.set_yticklabels([d.replace(" tissue", "") for d in doms_avail], fontsize=5.3)
        ax.set_xlim(-0.62, len(genes_present) - 0.38)
        ax.set_ylim(-0.62, len(doms_avail) - 0.38)
        ax.tick_params(length=2.2, width=0.55, pad=2.0)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#475569")
            sp.set_linewidth(0.60)
        fig.text(
            0.512,
            0.960,
            "HER2 H1 markers (*non-HVG)",
            ha="center",
            va="top",
            fontsize=6.1,
            color=INK,
        )
        ax.grid(True, linestyle="-", color="#E6EBF1", linewidth=0.45, alpha=0.90)
        ax.set_axisbelow(True)

        # Compact right-hand colorbar (upper half) + % pos. size legend (lower half)
        cax_d = fig.add_axes([0.830, 0.560, 0.024, 0.265])
        cbar = fig.colorbar(sc, cax=cax_d, orientation="vertical")
        cbar.outline.set_linewidth(0.45)
        cbar.outline.set_edgecolor("#475569")
        cbar.set_ticks([-1.5, 0.0, 1.5])
        cbar.set_ticklabels(["-1.5", "0", "1.5"])
        cbar.ax.tick_params(labelsize=5.05, length=1.8, width=0.45, pad=1.6)
        cbar.ax.set_title("Mean $z$", fontsize=5.15, pad=2.8, loc="left", color=INK)

        sz_handles = [
            plt.scatter(
                [],
                [],
                s=6.5 + 42.0 * f,
                facecolors="#95A2AE",
                edgecolors="#4A5A68",
                linewidths=0.30,
                label=f"{int(f * 100)}%",
            )
            for f in (0.25, 0.50, 1.00)
        ]
        leg_d = fig.legend(
            handles=sz_handles,
            title="% pos.",
            title_fontsize=5.15,
            frameon=False,
            loc="upper left",
            bbox_to_anchor=(0.816, 0.470),
            ncol=1,
            fontsize=5.05,
            handletextpad=0.18,
            labelspacing=0.32,
            borderpad=0.0,
            borderaxespad=0.0,
        )
        leg_d._legend_box.align = "left"
        p_d = save_panel(fig, tmp / "f3d.pdf")

        fig = plt.figure(figsize=(4.32, 1.48))
        gs = gridspec.GridSpec(
            1,
            4,
            figure=fig,
            wspace=0.065,
            left=0.008,
            right=0.885,
            top=0.740,
            bottom=0.145,
        )
        coords_hb = maps.coords(HB)
        kw_hb = markers[markers["sample"] == HB].set_index("gene").to_dict("index")
        hb_specs = [
            ("KRT8", "Invasive IDC"),
            ("TFF3", "DCIS / LCIS"),
            ("CD74", "Immune edge"),
            ("IGFBP4", "Healthy stroma"),
        ]
        last_sc = None
        for idx, (mg, niche_lbl) in enumerate(hb_specs):
            ax_m = fig.add_subplot(gs[0, idx])
            vals = maps.arrays[f"{HB}__marker_{mg}"]
            hi = float(np.quantile(vals, 0.98)) + 1e-6
            last_sc = ax_m.scatter(
                coords_hb[:, 0],
                coords_hb[:, 1],
                c=np.clip(vals / hi, 0.0, 1.0),
                cmap="magma_r",
                vmin=0.0,
                vmax=1.0,
                s=0.92,
                linewidths=0,
                rasterized=True,
            )
            ax_m.invert_yaxis()
            ax_m.set_aspect("equal", adjustable="box")
            ax_m.set_xticks([])
            ax_m.set_yticks([])
            for sp in ax_m.spines.values():
                sp.set_visible(False)
            ax_m.text(
                0.5,
                1.125,
                f"{mg}*",
                transform=ax_m.transAxes,
                ha="center",
                va="bottom",
                fontsize=5.5,
                fontweight="bold",
                fontstyle="italic",
                color=INK,
            )
            ax_m.text(
                0.5,
                1.012,
                niche_lbl,
                transform=ax_m.transAxes,
                ha="center",
                va="bottom",
                fontsize=5.05,
                color=INK,
            )
            h_val = float(kw_hb[mg]["H"])
            p_val = float(kw_hb[mg]["pval"])
            q_txt = "$p$<1e-300" if p_val < 1e-300 else f"$p$={p_val:.1e}"
            ax_m.set_xlabel(
                f"$H$={h_val:.0f} ({q_txt})", fontsize=5.05, labelpad=2.2, color=INK
            )
        fig.text(
            0.445,
            0.960,
            "HBRC1 non-HVG compartment markers*",
            ha="center",
            va="top",
            fontsize=6.1,
            color=INK,
        )
        cax_g = fig.add_axes([0.900, 0.295, 0.020, 0.340])
        cb_g = fig.colorbar(last_sc, cax=cax_g, orientation="vertical")
        cb_g.outline.set_linewidth(0.45)
        cb_g.outline.set_edgecolor("#475569")
        cb_g.set_ticks([0.0, 0.5, 1.0])
        cb_g.set_ticklabels(["0", "0.5", "1"])
        cb_g.ax.tick_params(labelsize=5.05, length=1.8, width=0.45, pad=1.6)
        cb_g.ax.set_title("Rel. expr.", fontsize=5.15, pad=2.8, loc="left", color=INK)
        p_e = save_panel(fig, tmp / "f3e.pdf")

        # Independent Pareto trade-off panels f (domain splitting) and g (internal fragmentation)
        comb = pd.read_table(maps.path / "scan.tsv").dropna(subset=["island_iou"])
        agg = (
            comb.groupby(["method", "res", "donor", "sample"])[
                ["island_iou", "split", "false_cut", "k"]
            ]
            .mean()
            .groupby(["method", "res", "donor"])
            .mean()
            .groupby(["method", "res"])
            .mean()
            .reset_index()
        )
        specs = [
            ("REALM", "REALM", METHOD_COLORS["REALM"], "-", 1.85, "o", 3.1, 7),
            (
                "Initial",
                "Initial ($t$=0)",
                METHOD_COLORS["Initial"],
                "--",
                1.25,
                "s",
                2.4,
                6,
            ),
            ("GraphPCA", "GraphPCA", METHOD_COLORS["GraphPCA"], "-", 1.10, "^", 2.3, 5),
            (
                "BANKSY_0.8",
                "BANKSY (0.8)",
                METHOD_COLORS["BANKSY_0.8"],
                "-.",
                1.10,
                "v",
                2.3,
                5,
            ),
            (
                "BANKSY_0.2",
                "BANKSY (0.2)",
                METHOD_COLORS["BANKSY_0.2"],
                ":",
                1.05,
                "d",
                2.2,
                4,
            ),
            (
                "CellCharter",
                "CellCharter",
                METHOD_COLORS["CellCharter"],
                "-",
                1.05,
                "P",
                2.3,
                3,
            ),
            (
                "Tessera",
                "Tessera (tile)",
                METHOD_COLORS["Tessera"],
                "--",
                1.05,
                "*",
                3.0,
                3,
            ),
            ("PCA", "PCA", METHOD_COLORS["PCA"], ":", 1.05, "x", 2.4, 2),
        ]

        def _make_pareto(
            xcol: str,
            xscale: float,
            xlabel: str,
            ttl: str,
            xlim: Tuple[float, float],
            xticks: List[float],
            show_ylab: bool,
        ):
            fig_p = plt.figure(figsize=(3.52, 1.48))
            ax_p = fig_p.add_axes([0.145, 0.23, 0.835, 0.61])
            for m, lbl, col, ls, lw, mk, ms, zo in specs:
                s = agg[agg["method"] == m].sort_values("res")
                ax_p.plot(
                    s[xcol].to_numpy() * xscale,
                    s["island_iou"].to_numpy(),
                    color=col,
                    linestyle=ls,
                    linewidth=lw,
                    marker=mk,
                    markersize=ms,
                    markeredgecolor="white" if mk != "x" else col,
                    markeredgewidth=0.32,
                    alpha=0.95 if m in ("REALM", "Initial") else 0.80,
                    label=lbl,
                    zorder=zo,
                )
            ax_p.annotate(
                "Better",
                xy=(0.04, 0.94),
                xytext=(0.16, 0.82),
                xycoords="axes fraction",
                textcoords="axes fraction",
                ha="left",
                va="top",
                fontsize=5.2,
                color=INK,
                fontweight="bold",
                arrowprops={
                    "arrowstyle": "->",
                    "color": INK,
                    "lw": 0.95,
                    "shrinkA": 1,
                    "shrinkB": 1,
                },
            )
            ax_p.set_xlim(*xlim)
            ax_p.set_xticks(xticks)
            ax_p.set_ylim(0.082, 0.54)
            ax_p.set_yticks([0.10, 0.20, 0.30, 0.40, 0.50])
            ax_p.tick_params(labelsize=5.3)
            ax_p.set_ylabel("Small-region IoU" if show_ylab else "", fontsize=5.8)
            ax_p.grid(True, linestyle="-", alpha=0.8)
            ax_p.set_axisbelow(True)
            fig_p.text(
                0.562,
                0.04,
                xlabel,
                ha="center",
                va="bottom",
                fontsize=5.6,
                color=INK,
            )
            fig_p.text(
                0.562,
                0.955,
                ttl,
                ha="center",
                va="top",
                fontsize=6.1,
                color=INK,
            )
            return fig_p

        def _make_pareto_broken(
            xcol: str,
            xscale: float,
            xlabel: str,
            ttl: str,
            left_lim: Tuple[float, float],
            left_ticks: List[float],
            right_lim: Tuple[float, float],
            right_ticks: List[float],
            show_ylab: bool,
        ):
            fig_p = plt.figure(figsize=(3.52, 1.48))
            gs_p = gridspec.GridSpec(
                1,
                2,
                figure=fig_p,
                width_ratios=[3.85, 1.10],
                wspace=0.06,
                left=0.095,
                right=0.980,
                top=0.84,
                bottom=0.23,
            )
            ax_l = fig_p.add_subplot(gs_p[0, 0])
            ax_r = fig_p.add_subplot(gs_p[0, 1], sharey=ax_l)
            for ax_cur in (ax_l, ax_r):
                for m, lbl, col, ls, lw, mk, ms, zo in specs:
                    s = agg[agg["method"] == m].sort_values("res")
                    ax_cur.plot(
                        s[xcol].to_numpy() * xscale,
                        s["island_iou"].to_numpy(),
                        color=col,
                        linestyle=ls,
                        linewidth=lw,
                        marker=mk,
                        markersize=ms,
                        markeredgecolor="white" if mk != "x" else col,
                        markeredgewidth=0.32,
                        alpha=0.95 if m in ("REALM", "Initial") else 0.80,
                        label=lbl,
                        zorder=zo,
                    )
                ax_cur.set_ylim(0.082, 0.54)
                ax_cur.set_yticks([0.10, 0.20, 0.30, 0.40, 0.50])
                ax_cur.tick_params(labelsize=5.3)
                ax_cur.grid(True, linestyle="-", alpha=0.8)
                ax_cur.set_axisbelow(True)
            ax_l.set_xlim(*left_lim)
            ax_l.set_xticks(left_ticks)
            ax_r.set_xlim(*right_lim)
            ax_r.set_xticks(right_ticks)
            ax_l.spines["right"].set_visible(False)
            ax_r.spines["left"].set_visible(False)
            ax_r.tick_params(axis="y", left=False, labelleft=False)
            d = 0.024
            dx_l = 0.011
            dx_r = dx_l * (3.85 / 1.10)
            kw_b = dict(color="#64748B", lw=0.65, clip_on=False, zorder=10)
            ax_l.plot((1 - dx_l, 1 + dx_l), (-d, +d), transform=ax_l.transAxes, **kw_b)
            ax_r.plot((-dx_r, +dx_r), (-d, +d), transform=ax_r.transAxes, **kw_b)
            ax_l.annotate(
                "Better",
                xy=(0.03, 0.94),
                xytext=(0.08, 0.82),
                xycoords="axes fraction",
                textcoords="axes fraction",
                ha="left",
                va="top",
                fontsize=5.2,
                color=INK,
                fontweight="bold",
                arrowprops={
                    "arrowstyle": "->",
                    "color": INK,
                    "lw": 0.95,
                    "shrinkA": 1,
                    "shrinkB": 1,
                },
            )
            ax_l.set_ylabel("Small-region IoU" if show_ylab else "", fontsize=5.8)
            fig_p.text(
                0.538,
                0.04,
                xlabel,
                ha="center",
                va="bottom",
                fontsize=5.6,
                color=INK,
            )
            fig_p.text(
                0.538,
                0.955,
                ttl,
                ha="center",
                va="top",
                fontsize=6.1,
                color=INK,
            )
            return fig_p

        p_f = save_panel(
            _make_pareto(
                "split",
                1.0,
                "Split entropy (nats, lower = less splitting)",
                "Small-region recovery vs domain splitting",
                (-0.08, 2.58),
                [0.0, 0.5, 1.0, 1.5, 2.0, 2.5],
                True,
            ),
            tmp / "f3f.pdf",
        )
        p_g = save_panel(
            _make_pareto_broken(
                "false_cut",
                100.0,
                "Within-class false-cut rate (%, lower = more coherent)",
                "Small-region recovery vs internal fragmentation",
                (-1.5, 38.0),
                [0, 10, 20, 30],
                (41.0, 76.5),
                [45, 60, 75],
                False,
            ),
            tmp / "f3g.pdf",
        )

        fig_leg = plt.figure(figsize=(7.4, 0.24))
        leg_handles = [
            plt.Line2D(
                [],
                [],
                color=col,
                linestyle=ls,
                linewidth=lw,
                marker=mk,
                markersize=ms * 0.85,
                markeredgecolor="white" if mk != "x" else col,
                markeredgewidth=0.32,
                label=lbl,
            )
            for _, lbl, col, ls, lw, mk, ms, _ in specs
        ]
        fig_leg.legend(
            handles=leg_handles,
            frameon=False,
            loc="center",
            ncol=8,
            fontsize=5.1,
            handlelength=1.05,
            columnspacing=0.58,
            handletextpad=0.22,
        )
        p_leg = save_panel(fig_leg, tmp / "f3fg_leg.pdf")

        x_left, x_right = 5.5, 180.5
        w_full = x_right - x_left
        hs = [w_full * measure_aspect(p) for p in row_paths]
        h_r4, [(x_d, w_d), (x_e, w_e)] = layout_equal_height_row(
            [p_d, p_e], x_left=x_left, x_right=x_right, gap_col=5.5
        )
        h_r5, [(x_f, w_f), (x_g, w_g)] = layout_equal_height_row(
            [p_f, p_g], x_left=x_left, x_right=x_right, gap_col=6.5
        )
        w_leg = 158.0
        x_leg = x_left + (w_full - w_leg) / 2.0
        h_leg = w_leg * measure_aspect(p_leg)
        m_top, m_bot, gap_sp, gap_blk = 1.8, 1.4, 1.0, 2.2
        total_h = math.ceil(
            m_top
            + sum(hs)
            + gap_sp * 2
            + gap_blk
            + h_r4
            + gap_blk
            + h_r5
            + 1.0
            + h_leg
            + m_bot
        )
        y1 = total_h - m_top
        y2 = y1 - hs[0] - gap_sp
        y3 = y2 - hs[1] - gap_sp
        y4 = y3 - hs[2] - gap_blk
        y5 = y4 - h_r4 - gap_blk
        y_leg = y5 - h_r5 - 1.0

        assemble_pdf_figure(
            stem="fig2",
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
                PdfPanel("d", x_d, y4, w_d, p_d, label_x=x_d - 3.6, label_y=y4),
                PdfPanel("e", x_e, y4, w_e, p_e, label_x=x_e - 3.6, label_y=y4),
                PdfPanel("f", x_f, y5, w_f, p_f, label_x=x_f - 3.6, label_y=y5),
                PdfPanel("g", x_g, y5, w_g, p_g, label_x=x_g - 3.6, label_y=y5),
                PdfPanel("", x_leg, y_leg, w_leg, p_leg, label_x=0, label_y=0),
            ],
            out_dir=out_dir,
        )


def main() -> None:
    setup_arial()
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
    build_fig2(Path(os.environ.get("REALM_OUT_DIR", str(ROOT / "results"))), out_dir)


if __name__ == "__main__":
    main()
