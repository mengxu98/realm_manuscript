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
from scipy.optimize import linear_sum_assignment

Image.MAX_IMAGE_PIXELS = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "functions"))

from pdf_assembly import PdfPanel, assemble_pdf_figure, layout_equal_height_row, measure_aspect
from style import (
    BLUE_MAIN,
    GRID,
    INK,
    MUTED,
    NAVY,
    TEAL,
    read_tsv,
    save_panel,
    setup_arial,
)


def _load_histology_crops(
    hist_dir: Path, npz_cpu: np.lib.npyio.NpzFile, max_px: int = 560
) -> Dict[str, Tuple[np.ndarray, np.ndarray, Tuple[float, float, float, float]]]:
    out: Dict[str, Tuple[np.ndarray, np.ndarray, Tuple[float, float, float, float]]] = {}

    for tag, img_name, sf_name in [
        ("HBRC1", "hbrc1_hires.png", "hbrc1_scalefactors.json"),
        ("DLPFC_151673", "dlpfc_151673_hires.png", "dlpfc_151673_scalefactors.json"),
    ]:
        sf = float(json.loads((hist_dir / sf_name).read_text())["tissue_hires_scalef"])
        coords = npz_cpu[f"{tag}__coords"] * sf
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
            crop = crop.resize((max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))), Image.LANCZOS)
        out[tag] = (np.asarray(crop), coords, (float(x0), float(x1), float(y1), float(y0)))

    sel = pd.read_table(hist_dir / "her2_h1_selection.tsv")
    lbl = pd.read_table(hist_dir / "her2_h1_labeled_coordinates.tsv")
    sel["key"] = sel["x"].round().astype(int).astype(str) + "_" + sel["y"].round().astype(int).astype(str)
    lbl["key"] = lbl["x"].round().astype(int).astype(str) + "_" + lbl["y"].round().astype(int).astype(str)
    m = lbl.merge(sel, on="key", suffixes=("_lbl", "_sel"))
    A = np.column_stack([m["pixel_x_lbl"].to_numpy(), m["pixel_y_lbl"].to_numpy(), np.ones(len(m))])
    bx, _, _, _ = np.linalg.lstsq(A, m["pixel_x_sel"].to_numpy(), rcond=None)
    by, _, _, _ = np.linalg.lstsq(A, m["pixel_y_sel"].to_numpy(), rcond=None)
    c_raw = npz_cpu["HER2_H1__coords"]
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
        crop_h1 = crop_h1.resize((max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))), Image.LANCZOS)
    out["HER2_H1"] = (np.asarray(crop_h1), coords_h1, (float(x0), float(x1), float(y1), float(y0)))

    return out


def build_fig3(res_root: Path, out_dir: Path) -> None:
    mech_dir = res_root / "mechanism_biology"
    hist_dir = mech_dir / "histology"
    sp_dir = res_root / "spatial_benchmark"
    uni_dir = res_root / "unified_g5"

    npz_cpu = np.load(mech_dir / "phase5_bio_viz_bundle.npz")
    meta_cpu = json.loads((mech_dir / "phase5_bio_viz_meta.json").read_text())
    npz_uni = np.load(uni_dir / "viz_fig3_fig4_maps.npz")
    meta_uni = json.loads((uni_dir / "viz_fig3_fig4_meta.json").read_text())
    npz_ext = np.load(uni_dir / "viz_fig3_extra.npz")
    meta_ext = json.loads((uni_dir / "viz_fig3_extra_meta.json").read_text())
    npz_cpu_au = np.load(uni_dir / "viz_fig3_cpu_auto_g5.npz")
    npz_gpu_au = np.load(uni_dir / "viz_fig3_gpu_auto_g5.npz")
    all_g5 = pd.read_table(uni_dir / "unified_26sections_all_methods_g5.tsv")

    dot_df = pd.read_table(uni_dir / "viz_her2_h1_marker_dotplot.tsv")
    st_df = pd.read_table(uni_dir / "summary_tableS7_structure_g5.tsv")
    hist_data = _load_histology_crops(hist_dir, npz_cpu)

    # Exact unified G5 5-seed mean +/- SD lookup per (sample, protocol, method) — 100% Auto Leiden matching Table 1
    sample_map = {
        "HBRC1": ("hbrc1_visium_blockA_sec1", "auto_leiden"),
        "HER2_H1": ("her2st_H1", "auto_leiden"),
        "DLPFC_151673": ("maynard_dlpfc_151673", "auto_leiden"),
    }
    def _g5_stat(tag: str, method: str) -> Tuple[float, float]:
        smp, prot = sample_map[tag]
        sub = all_g5[(all_g5["sample"] == smp) & (all_g5["protocol"] == prot) & (all_g5["method"] == method)]["macro"]
        return float(sub.mean()), float(sub.std(ddof=1))

    extra_pal = [
        "#CBD5E1", "#A8C6DC", "#E2C2A8", "#B7D8C5", "#D6C0D8",
        "#E5D4A1", "#B0BEC5", "#C5CBE3", "#D8C3B8", "#C1D9D0",
    ]

    def _align_colors(y_true: np.ndarray, pred: np.ndarray, pal: List) -> List:
        _, p = np.unique(pred, return_inverse=True)
        n_t = int(y_true.max()) + 1
        n_p = int(p.max()) + 1
        cm = np.zeros((n_t, n_p), dtype=np.int64)
        np.add.at(cm, (y_true, p), 1)
        col_ind, row_ind = linear_sum_assignment(-cm.T)
        lut = {}
        for col, row in zip(col_ind, row_ind):
            if cm[row, col] > 0:
                lut[int(col)] = pal[int(row) % len(pal)]
        ex_i = 0
        for col in range(n_p):
            if col not in lut:
                lut[col] = extra_pal[ex_i % len(extra_pal)]
                ex_i += 1
        return [lut[int(v)] for v in p]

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
        ("HBRC1", "a", "HBRC1\n(3,798, K=20)", 0.95, plt.cm.tab20),
        ("HER2_H1", "b", "HER2 H1\n(530, K=6)", 5.6, None),
        ("DLPFC_151673", "c", "DLPFC 151673\n(3,611, K=7)", 0.95, None),
    ]
    her2_pal = ["#E69F00", "#56B4E9", "#009E73", "#CC79A7", "#D55E00", "#0072B2"]
    dlpfc_pal = ["#1B9E77", "#D95F02", "#7570B3", "#E7298A", "#66A61E", "#E6AB02", "#2177B8"]

    with tempfile.TemporaryDirectory(prefix="realm_fig3_") as td:
        tmp = Path(td)
        row_paths: List[Path] = []
        for r_idx, (tag, r_let, r_lbl, pt_sz, cmap_obj) in enumerate(rows):
            img_arr, coords, extent = hist_data[tag]
            x0, x1, y1, y0 = extent
            y_true = npz_cpu[f"{tag}__y_true"]
            dom_names = meta_cpu[f"{tag}__domains"]
            n_d = len(dom_names)
            if tag == "HER2_H1":
                pal = her2_pal
            elif tag == "DLPFC_151673":
                pal = dlpfc_pal
            else:
                pal = [cmap_obj(i / max(n_d - 1, 1)) for i in range(n_d)]

            fig_h = 0.90 if tag == "HBRC1" else 0.95
            fig, axes = plt.subplots(1, 8, figsize=(7.25, fig_h), gridspec_kw={"wspace": 0.024})
            for c_idx, (m_key, m_title) in enumerate(cols):
                ax = axes[c_idx]
                if m_key == "HE":
                    ax.imshow(img_arr, extent=(x0, x1, y1, y0), interpolation="bilinear")
                    sub_t = m_title if r_idx == 0 else ""
                    for sp in ax.spines.values():
                        sp.set_visible(True)
                        sp.set_edgecolor("#CBD5E1")
                        sp.set_linewidth(0.45)
                else:
                    if m_key == "GT":
                        pt_cols = [pal[int(v) % len(pal)] for v in y_true]
                        sub_t = m_title if r_idx == 0 else ""
                    else:
                        if m_key in ("GraphST", "STAGATE"):
                            labels = npz_gpu_au[f"{tag}__{m_key}__auto_pred"]
                        else:
                            labels = npz_cpu_au[f"{tag}__{m_key}__auto_pred"]
                        pt_cols = _align_colors(y_true, labels, pal)
                        mf1, sf1 = _g5_stat(tag, m_key)
                        sc_str = f"F1={mf1:.2f}$\\pm${sf1:.2f}"
                        sub_t = f"{m_title}\n{sc_str}" if r_idx == 0 else sc_str

                    ax.scatter(coords[:, 0], coords[:, 1], c=pt_cols, s=pt_sz * 0.88, linewidths=0, rasterized=True)
                    for sp in ax.spines.values():
                        sp.set_visible(False)

                ax.set_xlim(x0, x1)
                ax.set_ylim(y1, y0)
                ax.set_aspect("equal", adjustable="box")
                ax.set_xticks([]); ax.set_yticks([])
                if sub_t:
                    ax.set_title(sub_t, fontsize=5.35, color=BLUE_MAIN if m_key == "REALM" else INK, fontweight="bold" if m_key == "REALM" else "normal", pad=1.8)
                if c_idx == 6:
                    ax.plot([-0.03, -0.03], [0.02, 0.98], transform=ax.transAxes, color="#94A3B8", linestyle="--", linewidth=0.6, clip_on=False)
                if c_idx == 0:
                    ax.set_ylabel(r_lbl, fontsize=5.7, fontweight="bold", labelpad=2.5)

            if tag in ("HER2_H1", "DLPFC_151673"):
                fig.subplots_adjust(bottom=0.115)
                handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=pal[i], markersize=3.7, label=dom_names[i]) for i in range(n_d)]
                fig.legend(handles=handles, frameon=False, loc="lower center", bbox_to_anchor=(0.51, -0.01), ncol=n_d, fontsize=5.4, handletextpad=0.16, columnspacing=0.58)
            row_paths.append(save_panel(fig, tmp / f"f3{r_let}.pdf"))

        fig, ax = plt.subplots(figsize=(4.45, 1.44))
        genes_ord = ["ERBB2", "KRT8", "KRT18", "KRT19", "MUC1", "FASN", "CD74", "IGHG1", "CD3D", "COL1A1", "FABP4"]
        genes_present = [g for g in genes_ord if g in set(dot_df["gene"])]
        h1_doms = meta_uni["HER2_H1__domains"]
        heldout_set = set(dot_df[dot_df["is_hvg"] == 0]["gene"])
        # Use exact auto_leiden matched-domain rows exported alongside Fig. 3b
        z_lut = {}
        if "domain" in dot_df.columns:
            for gn, grp in dot_df.groupby("gene"):
                mu = float(grp["mean_expr"].mean())
                sd = float(grp["mean_expr"].std(ddof=0)) + 1e-12
                for row in grp.itertuples():
                    z_lut[(str(row.domain), gn)] = ((float(row.mean_expr) - mu) / sd, float(row.pct_expr))
            doms_avail = [d for d in h1_doms if any((d, g) in z_lut for g in genes_present)]
            xs, ys, szs, cols_c = [], [], [], []
            for yi, dname in enumerate(doms_avail):
                for xi, gn in enumerate(genes_present):
                    if (dname, gn) in z_lut:
                        mz, fp = z_lut[(dname, gn)]
                        xs.append(xi); ys.append(yi); szs.append(8.0 + 50.0 * fp); cols_c.append(np.clip(mz, -1.6, 1.6))
        else:
            doms_avail = h1_doms
            yt_h1 = npz_uni["HER2_H1__y_true"]
            yp_h1 = npz_uni["HER2_H1__REALM__pred"]
            up_h1 = np.unique(yp_h1)
            cm_h1 = np.zeros((len(h1_doms), len(up_h1)), dtype=np.int64)
            for ti in range(len(h1_doms)):
                mt = yt_h1 == ti
                for pi, pv in enumerate(up_h1):
                    cm_h1[ti, pi] = int(np.sum(mt & (yp_h1 == pv)))
            r_h1, c_h1 = linear_sum_assignment(-cm_h1)
            dom_to_cl = {int(r): int(up_h1[c]) for r, c in zip(r_h1, c_h1)}
            for gn, grp in dot_df.groupby("gene"):
                mu = float(grp["mean_expr"].mean())
                sd = float(grp["mean_expr"].std(ddof=0)) + 1e-12
                for row in grp.itertuples():
                    z_lut[(int(row.cluster), gn)] = ((float(row.mean_expr) - mu) / sd, float(row.pct_expr))
            xs, ys, szs, cols_c = [], [], [], []
            for yi in range(len(h1_doms)):
                cl_id = dom_to_cl[yi]
                for xi, gn in enumerate(genes_present):
                    mz, fp = z_lut[(cl_id, gn)]
                    xs.append(xi); ys.append(yi); szs.append(8.0 + 50.0 * fp); cols_c.append(np.clip(mz, -1.6, 1.6))
        sc = ax.scatter(xs, ys, s=szs, c=cols_c, cmap="RdBu_r", norm=Normalize(-1.6, 1.6), edgecolors="#4A5A68", linewidths=0.30)
        ax.set_xticks(range(len(genes_present)))
        ax.set_xticklabels([f"{g}*" if g in heldout_set else g for g in genes_present], rotation=32, ha="right", fontsize=5.6)
        ax.set_yticks(range(len(doms_avail)))
        ax.set_yticklabels([d.replace(" tissue", "") for d in doms_avail], fontsize=5.7)
        ax.set_xlim(-0.6, len(genes_present) - 0.4)
        ax.set_ylim(-0.6, len(doms_avail) - 0.4)
        ax.set_title("HER2 H1 markers (*held-out non-HVG)", pad=5, fontsize=6.5)
        ax.grid(True, linestyle="-", alpha=0.65)
        ax.set_axisbelow(True)
        sz_handles = [
            plt.scatter([], [], s=8.0 + 50.0 * f, facecolors="#95A2AE", edgecolors="#4A5A68", linewidths=0.30, label=f"{int(f * 100)}%")
            for f in (0.25, 0.50, 1.00)
        ]
        ax.text(0.28, -0.34, "% pos.:", transform=ax.transAxes, ha="right", va="center", fontsize=4.8, color=MUTED)
        ax.legend(handles=sz_handles, frameon=False, loc="center left", bbox_to_anchor=(0.29, -0.34), ncol=3, fontsize=4.7, handletextpad=0.08, columnspacing=0.45)
        cbar = fig.colorbar(sc, ax=ax, fraction=0.038, pad=0.025)
        cbar.outline.set_linewidth(0.45)
        cbar.set_label("Mean z-score", fontsize=5.6)
        cbar.ax.tick_params(labelsize=5.3)
        p_d = save_panel(fig, tmp / "f3d.pdf")

        fig = plt.figure(figsize=(3.95, 1.24))
        gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.05, left=0.02, right=0.98, top=0.88, bottom=0.28)
        coords_hb = npz_cpu["HBRC1__coords"]
        kw_hb = meta_ext["HBRC1__kw"]
        last_sc = None
        for idx, mg in enumerate(["ERBB2", "CD74", "FASN"]):
            ax_m = fig.add_subplot(gs[0, idx])
            vals = npz_cpu[f"HBRC1__marker_{mg}"]
            hi = float(np.quantile(vals, 0.98)) + 1e-6
            last_sc = ax_m.scatter(coords_hb[:, 0], coords_hb[:, 1], c=np.clip(vals / hi, 0.0, 1.0), cmap="magma_r", vmin=0.0, vmax=1.0, s=0.90, linewidths=0, rasterized=True)
            ax_m.invert_yaxis(); ax_m.set_aspect("equal", adjustable="box")
            ax_m.set_xticks([]); ax_m.set_yticks([])
            for sp in ax_m.spines.values():
                sp.set_visible(False)
            h_val = float(kw_hb[mg]["H"])
            p_val = float(kw_hb[mg]["pval"])
            q_txt = "p<1e-300" if p_val < 1e-300 else f"p={p_val:.0e}"
            ax_m.set_xlabel(f"{mg}*\nH={h_val:.0f}, {q_txt}", fontsize=5.1, labelpad=1.2)
            if idx == 1:
                ax_m.set_title("HBRC1 held-out non-HVG spatial markers*", fontsize=6.4, pad=4.0)
        cax_g = fig.add_axes([0.27, 0.08, 0.46, 0.042])
        cb_g = fig.colorbar(last_sc, cax=cax_g, orientation="horizontal")
        cb_g.outline.set_linewidth(0.40)
        cb_g.set_ticks([0.0, 0.5, 1.0]); cb_g.set_ticklabels(["0", "0.5", "1.0"])
        cb_g.ax.tick_params(labelsize=4.9, length=1.8, width=0.45, pad=1.4)
        cb_g.set_label("Relative expression (98th pct scaled)", fontsize=5.0, labelpad=1.0)
        p_e = save_panel(fig, tmp / "f3e.pdf")

        names = {
            "Initial": "Initial (ablation)",
            "PCA": "PCA",
            "GraphPCA": "GraphPCA",
            "BANKSY_0.2": "BANKSY (0.2)",
            "BANKSY_0.8": "BANKSY (0.8)",
            "CellCharter": "CellCharter",
            "Tessera": "Tessera (tile)",
        }
        external = ["Initial", "PCA", "GraphPCA", "BANKSY_0.2", "BANKSY_0.8", "CellCharter", "Tessera"]
        fig, (ax3, ax4) = plt.subplots(1, 2, figsize=(7.25, 1.08), gridspec_kw={"wspace": 0.62})
        for ax_f, rule, ttl, show_y in [
            (ax3, "split0.05", "Component IoU (matched split entropy)", True),
            (ax4, "cut0.02", "Component IoU (matched false-cut rate)", False),
        ]:
            frame = st_df[(st_df.rule == rule) & (st_df.metric == "island_iou")].set_index("other").loc[external]
            ys = np.arange(len(external))[::-1]
            ax_f.axvline(0, color=MUTED, lw=0.75, ls="--", zorder=1)
            ax_f.axhline(len(external) - 1.5, color="#94A3B8", lw=0.60, ls="--", zorder=1)
            for y_i, (k, row) in zip(ys, frame.iterrows()):
                c = NAVY if k == "Initial" else TEAL
                lo, hi, ch = float(row.lo), float(row.hi), float(row.change)
                ax_f.plot([lo, hi], [y_i, y_i], color=c, lw=1.25, solid_capstyle="round", zorder=2)
                ax_f.scatter(ch, y_i, s=16, c=c, edgecolors="white", lw=0.45, zorder=3)
                ax_f.text(1.03, y_i, f"{ch:+.2f} [{lo:+.2f}, {hi:+.2f}]", transform=ax_f.get_yaxis_transform(), ha="left", va="center", fontsize=5.0, color=INK)
            ax_f.set_yticks(ys)
            ax_f.set_yticklabels([names[k] for k in external] if show_y else [], fontsize=5.5)
            ax_f.set_ylim(-0.50, len(external) - 0.50)
            ax_f.set_xlim(-0.115, 0.255)
            ax_f.set_xticks([-0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20, 0.25])
            ax_f.set_xlabel("Change in component IoU (95% donor CI)", fontsize=5.7, labelpad=1.5)
            ax_f.tick_params(axis="y", length=0)
            ax_f.set_title(ttl, fontsize=6.2, pad=3.2)
            ax_f.spines["left"].set_visible(False)
            ax_f.grid(axis="x", linestyle="-", alpha=0.8)
            ax_f.grid(axis="y", lw=0.4, color=GRID)
            ax_f.set_axisbelow(True)
        p_f = save_panel(fig, tmp / "f3f.pdf")

        x_left, x_right = 5.5, 180.5
        w_full = x_right - x_left
        hs = [w_full * measure_aspect(p) for p in row_paths]
        h_r4, [(x_d, w_d), (x_e, w_e)] = layout_equal_height_row([p_d, p_e], x_left=x_left, x_right=x_right, gap_col=6.0)
        h_r5 = w_full * measure_aspect(p_f)
        m_top, m_bot, gap_sp, gap_blk = 1.8, 1.6, 1.0, 2.2
        total_h = math.ceil(m_top + sum(hs) + gap_sp * 2 + gap_blk + h_r4 + gap_blk + h_r5 + m_bot)
        y1 = total_h - m_top
        y2 = y1 - hs[0] - gap_sp
        y3 = y2 - hs[1] - gap_sp
        y4 = y3 - hs[2] - gap_blk
        y5 = y4 - h_r4 - gap_blk

        assemble_pdf_figure(
            stem="fig3",
            page=(183.0, float(total_h)),
            panels=[
                PdfPanel("a", x_left, y1, w_full, row_paths[0], label_x=x_left - 3.6, label_y=y1),
                PdfPanel("b", x_left, y2, w_full, row_paths[1], label_x=x_left - 3.6, label_y=y2),
                PdfPanel("c", x_left, y3, w_full, row_paths[2], label_x=x_left - 3.6, label_y=y3),
                PdfPanel("d", x_d, y4, w_d, p_d, label_x=x_d - 3.6, label_y=y4),
                PdfPanel("e", x_e, y4, w_e, p_e, label_x=x_e - 3.6, label_y=y4),
                PdfPanel("f", x_left, y5, w_full, p_f, label_x=x_left - 3.6, label_y=y5),
            ],
            out_dir=out_dir,
        )


def main() -> None:
    setup_arial()
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
    build_fig3(Path(os.environ.get("REALM_OUT_DIR", str(ROOT / "results"))), out_dir)


if __name__ == "__main__":
    main()
