import os
from collections import defaultdict
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Dict, List
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "functions"))

from pdf_assembly import PdfPanel, assemble_pdf_figure, layout_equal_height_row, measure_aspect
from style import (
    BLUE_LIGHT,
    BLUE_MAIN,
    GRAY_DARK,
    GRAY_LIGHT,
    INK,
    MYELOID_UMAP_PAL,
    NAVY,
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


def _hungarian_align(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    ut, up = np.unique(y_true), np.unique(y_pred)
    cm = np.zeros((len(ut), len(up)), dtype=np.int64)
    for i, t in enumerate(ut):
        mt = y_true == t
        for j, p in enumerate(up):
            cm[i, j] = int(np.sum(mt & (y_pred == p)))
    r, c = linear_sum_assignment(-cm)
    lut = {int(up[j]): int(ut[i]) for i, j in zip(r, c)}
    return np.array([lut.get(int(p), int(p)) for p in y_pred], dtype=np.int64)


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


def build_fig4(res_root: Path, out_dir: Path) -> None:
    sp_dir = res_root / "spatial_benchmark"
    mech_dir = res_root / "mechanism_biology"
    sc_dir = res_root / "scrna_crossspecies"
    ws_dir = res_root / "wholeslide_scaling"
    benchmark_dir = res_root / "benchmark_runs"
    tess_dir = res_root / "tessera_comparison"
    u_dir = res_root / "unified_g5"

    df26 = read_tsv(u_dir / "unified_26sections_all_methods_g5.tsv")
    sc_g5 = read_tsv(u_dir / "part2_scrna_g5.tsv")
    ws_g5 = read_tsv(u_dir / "part2_wholeslide_xenium_g5.tsv")
    tess_ws = read_tsv(tess_dir / "tessera_wholeslide_xenium.tsv")
    npz_st = np.load(sp_dir / "STAGATE_Official_all_viz.npz")
    npz_cpu = np.load(mech_dir / "phase5_bio_viz_bundle.npz")
    meta_cpu = json.loads((mech_dir / "phase5_bio_viz_meta.json").read_text())
    npz_u = np.load(u_dir / "viz_fig3_fig4_maps.npz")
    meta_u = json.loads((u_dir / "viz_fig3_fig4_meta.json").read_text())

    pb_npz = np.load(sc_dir / "pbmc3k_scrna_umap.npz")
    pb_meta = json.loads((sc_dir / "pbmc3k_scrna_meta.json").read_text())
    ws_rows_old = read_tsv(ws_dir / "xenium_wholeslide_raw.tsv")
    cpp_sc = read_tsv(ws_dir / "realm_scaling.tsv")
    cpp_ws = read_tsv(ws_dir / "realm_wholeslide.tsv")
    st_ws = json.loads((ws_dir / "ws_probe_STAGATE_Official.json").read_text())

    gal_npz = np.load(benchmark_dir / "gallery_spatial.npz")
    gal_meta = json.loads((benchmark_dir / "gallery_spatial_meta.json").read_text())
    ws_r1_rm_npz = np.load(u_dir / "viz_Xenium_Rep1_WS__REALM.npz")
    ws_r1_in_npz = np.load(u_dir / "viz_Xenium_Rep1_WS__Initial.npz")
    ws_r1_bk_npz = np.load(u_dir / "viz_Xenium_Rep1_WS__BANKSY_0.2.npz")
    st_cpu_au = np.load(u_dir / "viz_fig4e_starmap_cpu_auto_g5.npz")
    st_gpu_au = np.load(u_dir / "viz_fig4e_starmap_gpu_auto_g5.npz")

    def _sc_mean(ds: str, meth: str, proto: str, col: str) -> float:
        vals = [float(r[col]) for r in sc_g5 if r["dataset"] == ds and r["method"] == meth and r["protocol"] == proto]
        return float(np.mean(vals))

    with tempfile.TemporaryDirectory(prefix="realm_fig4_") as td:
        tmp = Path(td)

        lin_order = ["Erythroid", "MEP", "Megakaryocyte", "GMP", "Monocyte", "Neutrophil", "Baso / DC"]
        lin_pal = MYELOID_UMAP_PAL
        sc_doms = meta_cpu["paul15__domains"]
        y_sc = npz_cpu["paul15__y_true"]
        cell_cols = [lin_pal[lineage_group(sc_doms[int(i)])] for i in y_sc]

        fig, ax_u = plt.subplots(figsize=(2.48, 1.82))
        um = npz_cpu["paul15__CLARIM__umap"]
        my_au_ari = _sc_mean("Paul15", "REALM", "auto_leiden", "ari")
        my_tw = _sc_mean("Paul15", "REALM", "auto_leiden", "tw")
        ax_u.scatter(um[:, 0], um[:, 1], c=cell_cols, s=2.0, alpha=0.90, linewidths=0, rasterized=True)
        set_square_umap(ax_u, um, pad=0.06)
        style_umap_corner_axes(ax_u, show_y=True, frac=0.20, fontsize=5.3)
        ax_u.set_title(f"Mouse myeloid (REALM, K=19)\nAuto ARI={my_au_ari:.3f}, TW={my_tw:.3f}", fontsize=5.8, color=BLUE_MAIN, fontweight="bold", pad=3.0)
        fig.subplots_adjust(bottom=0.23, top=0.84)
        handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=lin_pal[l], markersize=3.5, label=l) for l in lin_order]
        fig.legend(handles=handles, frameon=False, loc="lower center", bbox_to_anchor=(0.51, -0.02), ncol=4, fontsize=4.60, handletextpad=0.12, columnspacing=0.38, labelspacing=0.16)
        p_a = save_panel(fig, tmp / "f4a.pdf")

        pb_doms = pb_meta["pbmc3k__domains"]
        pb_y = pb_npz["pbmc3k__y_true"]
        pb_pal = PBMC_UMAP_PAL
        pb_cols = [pb_pal[int(i) % len(pb_pal)] for i in pb_y]

        fig, ax_pb = plt.subplots(figsize=(2.48, 1.82))
        um_pb = pb_npz["pbmc3k__CLARIM__umap"]
        pb_tw = _sc_mean("PBMC3k", "REALM", "auto_leiden", "tw")
        pb_est_f1 = _sc_mean("PBMC3k", "REALM", "auto_leiden", "macro")
        ax_pb.scatter(um_pb[:, 0], um_pb[:, 1], c=pb_cols, s=2.0, alpha=0.90, linewidths=0, rasterized=True)
        set_square_umap(ax_pb, um_pb, pad=0.06)
        style_umap_corner_axes(ax_pb, show_y=True, frac=0.20, fontsize=5.3)
        ax_pb.set_title(f"Human PBMC 3k (REALM, 8 types)\nAuto F1={pb_est_f1:.3f}, TW={pb_tw:.3f}", fontsize=5.8, color=BLUE_MAIN, fontweight="bold", pad=3.0)
        fig.subplots_adjust(bottom=0.23, top=0.84)
        pb_short = [d.replace(" Monocytes", " Mono").replace(" cells", "").replace("Dendritic", "DC").replace("Megakaryocytes", "Mk") for d in pb_doms]
        pb_handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=pb_pal[i % len(pb_pal)], markersize=3.4, label=pb_short[i]) for i in range(len(pb_short))]
        fig.legend(handles=pb_handles, frameon=False, loc="lower center", bbox_to_anchor=(0.51, -0.02), ncol=4, fontsize=4.45, handletextpad=0.10, columnspacing=0.30, labelspacing=0.16)
        p_b = save_panel(fig, tmp / "f4b.pdf")

        fig, ax_scb = plt.subplots(figsize=(3.35, 1.82))
        sc_ord = ["REALM", "DiffMap", "LapEigen", "PCA", "Initial"]
        sc_lbl = ["REALM", "DiffMap", "LapEigen", "PCA", "Initial\n(ablation)"]
        my_ari = [_sc_mean("Paul15", m, "auto_leiden", "ari") for m in sc_ord]
        pb_est_m = [_sc_mean("PBMC3k", m, "auto_leiden", "ari") for m in sc_ord]
        pb_km_m = [_sc_mean("PBMC3k", m, "kmeans_oracle_k", "ari") for m in sc_ord]
        x_s = np.array([0.0, 1.0, 2.0, 3.0, 4.28])
        ws = 0.24
        ax_scb.bar(x_s - ws, my_ari, width=ws, color=TEAL, edgecolor="none", linewidth=0, label="Myeloid auto")
        ax_scb.bar(x_s, pb_est_m, width=ws, color=BLUE_MAIN, edgecolor="none", linewidth=0, label="PBMC auto")
        ax_scb.bar(x_s + ws, pb_km_m, width=ws, color=BLUE_LIGHT, edgecolor="none", linewidth=0, label="PBMC k-means")
        ax_scb.axvline(3.64, color=GRAY_DARK, linestyle="--", linewidth=0.75, alpha=0.65, zorder=1)
        ax_scb.text(1.5, 0.97, "External comparison", ha="center", va="top", fontsize=4.8, color=GRAY_DARK, style="italic")
        ax_scb.text(4.28, 0.97, "Ablation", ha="center", va="top", fontsize=4.8, color=GRAY_DARK, style="italic")
        ax_scb.set_xticks(x_s)
        ax_scb.set_xticklabels(sc_lbl, fontsize=5.3)
        ax_scb.get_xticklabels()[0].set_fontweight("bold")
        ax_scb.get_xticklabels()[0].set_color(BLUE_MAIN)
        ax_scb.set_xlim(-0.55, 4.82)
        ax_scb.set_ylim(0.0, 1.04)
        ax_scb.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax_scb.set_ylabel("ARI (\u03c9 = 0)", fontsize=5.9)
        ax_scb.set_title("Cross-species scRNA-seq", fontsize=6.4, pad=5.5)
        ax_scb.grid(axis="y", linestyle="-", alpha=0.8)
        ax_scb.set_axisbelow(True)
        ax_scb.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.50, -0.26), ncol=3, fontsize=4.75, handlelength=0.78, columnspacing=0.45, handletextpad=0.22)
        p_c = save_panel(fig, tmp / "f4c.pdf")

        def _coh_auto_f1(coh: str, meth: str) -> float:
            vals = [float(r["macro"]) for r in df26 if r["cohort"] == coh and r["method"] == meth and r["protocol"] == "auto_leiden"]
            return float(np.mean(vals))

        ws_au: Dict[str, float] = {}
        ws_km: Dict[str, float] = {}
        for m in ("REALM", "BANKSY_0.2", "PCA", "GraphPCA", "CellCharter"):
            s_au = [float(np.mean([float(r["macro"]) for r in ws_g5 if r["slide"] == sl and r["method"] == m and r["protocol"] == "auto_leiden"])) for sl in ("Xenium_Rep1_WS", "Xenium_Rep2_WS")]
            s_km = [float(np.mean([float(r["ari"]) for r in ws_g5 if r["slide"] == sl and r["method"] == m and r["protocol"] == "kmeans_oracle_k"])) for sl in ("Xenium_Rep1_WS", "Xenium_Rep2_WS")]
            ws_au[m] = float(np.mean(s_au))
            ws_km[m] = float(np.mean(s_km))
        ws_au["Tessera"] = float(np.mean([float(r["macro"]) for r in tess_ws if r["protocol"] == "auto_leiden" and r["graph"] == "G5_umap_fuzzy"]))
        ws_km["Tessera"] = float(np.mean([float(r["ari"]) for r in tess_ws if r["protocol"] == "kmeans_oracle_k"]))
        ws_km["STAGATE"] = float(st_ws["heads"]["kmeans_oracle_k"]["ari"])

        m_ord = ["REALM", "BANKSY_0.2", "PCA", "SEDR", "GraphPCA", "STAGATE", "GraphST", "Tessera", "CellCharter"]
        m_lbl = ["REALM", "BANKSY (0.2)", "PCA", "SEDR", "GraphPCA", "STAGATE*", "GraphST", "Tessera", "CellCharter"]
        y_st = np.arange(len(m_ord))[::-1]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.32, 2.42), sharey=True, gridspec_kw={"wspace": 0.14})
        for idx, m in enumerate(m_ord):
            yi = y_st[idx]
            vx, vs = _coh_auto_f1("XeniumROI", m), _coh_auto_f1("STARmap", m)
            c_line = BLUE_LIGHT if m == "REALM" else GRAY_LIGHT
            ax1.plot([vx, vs], [yi, yi], color=c_line, linewidth=1.85, zorder=2)
            ax1.scatter(vx, yi, s=25, color=BLUE_MAIN if m == "REALM" else GRAY_DARK, marker="o", edgecolors="white", linewidths=0.45, zorder=4, label="Xenium tumor" if idx == 0 else None)
            ax1.scatter(vs, yi, s=23, color="white", edgecolors=ORANGE if m != "REALM" else BLUE_MAIN, marker="D", linewidths=0.95, zorder=3, label="STARmap cortex" if idx == 0 else None)
        ax1.set_yticks(y_st)
        ax1.set_yticklabels(m_lbl, fontsize=5.2)
        ax1.get_yticklabels()[0].set_fontweight("bold")
        ax1.get_yticklabels()[0].set_color(BLUE_MAIN)
        ax1.set_xlim(0.14, 0.76)
        ax1.set_xticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
        ax1.set_ylim(-0.6, len(m_ord) - 0.4)
        ax1.tick_params(axis="y", length=0)
        ax1.spines["left"].set_visible(False)
        ax1.set_xlabel("Auto Macro-F1")
        ax1.set_title("Cross-imaging performance\n(Xenium vs STARmap)", pad=6, fontsize=6.6)
        ax1.grid(axis="x", linestyle="-", alpha=0.8)
        ax1.grid(axis="y", linestyle="-", alpha=0.45)
        ax1.set_axisbelow(True)
        ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.21), ncol=2, fontsize=4.8, handletextpad=0.15, columnspacing=0.40)

        h_ws = 0.34
        for idx, m in enumerate(m_ord):
            yi = y_st[idx]
            if m in ("SEDR", "GraphST"):
                ax2.text(0.215, yi, "Dense est. >200 GiB", ha="center", va="center", fontsize=4.7, style="italic", color=RED)
            elif m == "STAGATE":
                vk = ws_km[m]
                ax2.barh(yi - h_ws / 2, vk, height=h_ws, color=GRAY_LIGHT, edgecolor="none", linewidth=0)
                ax2.text(0.015, yi + h_ws / 2, "Auto N/A (Rep1 only)", ha="left", va="center", fontsize=4.3, style="italic", color=GRAY_DARK)
            else:
                vl, vk = ws_au[m], ws_km[m]
                ax2.barh(yi + h_ws / 2, vl, height=h_ws, color=BLUE_MAIN if m == "REALM" else GRAY_DARK, edgecolor="none", linewidth=0, label="Auto F1 (2 slides)" if idx == 0 else None)
                ax2.barh(yi - h_ws / 2, vk, height=h_ws, color=BLUE_LIGHT if m == "REALM" else GRAY_LIGHT, edgecolor="none", linewidth=0, label="k-means ARI" if idx == 0 else None)
        ax2.set_xlim(0.0, 0.47)
        ax2.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4])
        ax2.set_xlabel("Score (272k cells)")
        ax2.set_title("Whole-slide Xenium\n(272k real cells)", pad=6, fontsize=6.6)
        ax2.grid(axis="x", linestyle="-", alpha=0.8)
        ax2.set_axisbelow(True)
        ax2.tick_params(axis="y", length=0)
        ax2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.50, -0.21), ncol=2, fontsize=4.8, handlelength=0.8, columnspacing=0.40)
        p_d = save_panel(fig, tmp / "f4d.pdf")

        extra_pal = ["#CBD5E1", "#A8C6DC", "#E2C2A8", "#B7D8C5", "#D6C0D8", "#E5D4A1", "#B0BEC5"]
        def _align_auto_colors(yt: np.ndarray, yp: np.ndarray, pal: List[str]) -> List[str]:
            _, p = np.unique(yp, return_inverse=True)
            nt, np_ = int(yt.max()) + 1, int(p.max()) + 1
            cm = np.zeros((nt, np_), dtype=np.int64)
            np.add.at(cm, (yt, p), 1)
            ci, ri = linear_sum_assignment(-cm.T)
            lut = {int(c): pal[int(r) % len(pal)] for c, r in zip(ci, ri) if cm[r, c] > 0}
            ei = 0
            for c in range(np_):
                if c not in lut:
                    lut[c] = extra_pal[ei % len(extra_pal)]
                    ei += 1
            return [lut[int(v)] for v in p]

        fig, axes = plt.subplots(4, 1, figsize=(2.42, 2.42), gridspec_kw={"hspace": 0.36})
        c_st = npz_u["STARmap__coords"]
        yt_st = npz_u["STARmap__y_true"]
        dom_st = meta_u["STARmap__domains"]
        gp_vals = [float(r["macro"]) for r in df26 if r["cohort"] == "STARmap" and r["method"] == "GraphPCA" and r["protocol"] == "auto_leiden"]
        sg_vals = [float(r["macro"]) for r in df26 if r["cohort"] == "STARmap" and r["method"] == "STAGATE" and r["protocol"] == "auto_leiden"]
        rm_vals = [float(r["macro"]) for r in df26 if r["cohort"] == "STARmap" and r["method"] == "REALM" and r["protocol"] == "auto_leiden"]
        st_pal = ["#1B9E77", "#D95F02", "#7570B3", "#E7298A", "#66A61E", "#E6AB02", "#2177B8"]
        for idx, (pt_cols, ttl, is_blue) in enumerate([
            ([st_pal[int(v) % len(st_pal)] for v in yt_st], "STARmap GT (7 layers, 1,207 cells)", False),
            (_align_auto_colors(yt_st, st_cpu_au["STARmap__GraphPCA__auto_pred"], st_pal), f"GraphPCA (Auto F1={np.mean(gp_vals):.3f}$\\pm${np.std(gp_vals, ddof=1):.3f})", False),
            (_align_auto_colors(yt_st, st_gpu_au["STARmap__STAGATE__auto_pred"], st_pal), f"STAGATE (Auto F1={np.mean(sg_vals):.3f}$\\pm${np.std(sg_vals, ddof=1):.3f})", False),
            (_align_auto_colors(yt_st, st_cpu_au["STARmap__REALM__auto_pred"], st_pal), f"REALM (Auto F1={np.mean(rm_vals):.3f}$\\pm${np.std(rm_vals, ddof=1):.3f})", True),
        ]):
            ax_s = axes[idx]
            ax_s.scatter(c_st[:, 0], c_st[:, 1], c=pt_cols, s=1.8, linewidths=0, rasterized=True)
            ax_s.set_aspect("equal", adjustable="box")
            ax_s.set_xticks([])
            ax_s.set_yticks([])
            for sp in ax_s.spines.values():
                sp.set_visible(False)
            ax_s.set_title(ttl, fontsize=5.2, color=BLUE_MAIN if is_blue else INK, fontweight="bold" if is_blue else "normal", pad=1.6)
        fig.subplots_adjust(bottom=0.09, top=0.93)
        st_handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=st_pal[i % len(st_pal)], markersize=3.5, label=dom_st[i]) for i in range(len(dom_st))]
        fig.legend(handles=st_handles, frameon=False, loc="lower center", bbox_to_anchor=(0.50, -0.02), ncol=7, fontsize=4.8, handletextpad=0.10, columnspacing=0.34)
        p_e = save_panel(fig, tmp / "f4e.pdf")

        fig, ax = plt.subplots(figsize=(2.48, 2.42))
        ns_cpp = np.array([int(r["n_spots"]) for r in cpp_sc], dtype=float)
        tc_cpp = np.array([float(r["cpp_wall_s"]) for r in cpp_sc], dtype=float)
        rss_cpp = np.array([float(r["peak_rss_mb"]) for r in cpp_sc], dtype=float) / 1024.0
        ax.set_xscale("log")
        ax.set_yscale("log")
        ref_x = np.array([5.0, 200.0])
        ref_y = tc_cpp[0] * (ref_x / 5.0)
        ax.plot(ref_x, ref_y, color=GRAY_LIGHT, linestyle="--", linewidth=0.85, zorder=1)
        ax.text(44, 48, "O(N)", fontsize=4.7, color=GRAY_DARK, rotation=31)
        ax.plot(ns_cpp / 1000.0, tc_cpp, color=BLUE_MAIN, linewidth=1.35, zorder=3)
        ax.scatter(ns_cpp / 1000.0, tc_cpp, s=15.0 + 17.0 * rss_cpp, color=BLUE_MAIN, edgecolors="white", linewidths=0.5, zorder=4, label="REALM (size=GiB)")
        ws_t1 = float(np.mean([float(r["cpp_wall_s"]) for r in cpp_ws if r["cohort"] == "Xenium_Rep1_WS"]))
        ws_t2 = float(np.mean([float(r["cpp_wall_s"]) for r in cpp_ws if r["cohort"] == "Xenium_Rep2_WS"]))
        ws_r1 = float(np.mean([float(r["peak_rss_mb"]) for r in cpp_ws if r["cohort"] == "Xenium_Rep1_WS"])) / 1024.0
        ax.scatter([114.483, 158.030], [ws_t2, ws_t1], marker="*", s=60, color=ORANGE, edgecolors="white", linewidths=0.45, zorder=6, label="REALM WS (CPU)")
        ax.scatter([158.030], [float(st_ws["embed_wall_seconds"])], marker="^", s=34, color=GRAY_DARK, edgecolors="white", linewidths=0.45, zorder=6, label="STAGATE (V100)")
        ts_t1 = float(np.mean([float(r["wall_r_s"]) for r in tess_ws if r["sample"] == "xenium_rep1_ws"]))
        ts_t2 = float(np.mean([float(r["wall_r_s"]) for r in tess_ws if r["sample"] == "xenium_rep2_ws"]))
        ax.scatter([114.483, 158.030], [ts_t2, ts_t1], marker="D", s=24, color=PURPLE, edgecolors="white", linewidths=0.45, zorder=6, label="Tessera (CPU)")
        fast_ws_t = [
            float(np.mean([float(r["embed_wall_seconds"]) for r in ws_rows_old if r["donor_id"] == "Xenium_Rep1_WS" and r["method"] == fm]))
            for fm in ("BANKSY", "CellCharter", "GraphPCA")
        ]
        ax.scatter([158.030] * 3, fast_ws_t, marker="v", s=24, color=TEAL, edgecolors="white", linewidths=0.45, zorder=6, label="1-pass CPU (WS)")
        ax.annotate("BANKSY / CC / GPCA\n(2.8–4.5 s)", (158.030, float(np.mean(fast_ws_t))), xytext=(-54, -2), textcoords="offset points", fontsize=4.3, color=TEAL, va="center")
        ax.annotate(f"{rss_cpp[0]:.2f} GiB", (ns_cpp[0] / 1000.0, tc_cpp[0]), xytext=(6, -5), textcoords="offset points", fontsize=4.7, color=NAVY)
        ax.annotate(f"{rss_cpp[-1]:.1f} GiB", (ns_cpp[-1] / 1000.0, tc_cpp[-1]), xytext=(0, -15), textcoords="offset points", ha="center", fontsize=4.7, color=NAVY, fontweight="bold")
        slope_cpp = float(np.polyfit(np.log(ns_cpp), np.log(tc_cpp), 1)[0])
        ax.text(0.05, 0.78, f"slope = {slope_cpp:.2f}\n158k: {ws_t1:.0f} s, {ws_r1:.1f} GiB", transform=ax.transAxes, fontsize=4.95, color=NAVY)
        ax.set_xticks([5, 20, 50, 100, 200])
        ax.set_xticklabels(["5", "20", "50", "100", "200"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_yticks([1, 3, 10, 30, 100, 200])
        ax.set_yticklabels(["1", "3", "10", "30", "100", "200"])
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(4.0, 250.0)
        ax.set_ylim(0.75, 290.0)
        ax.set_xlabel("Cells / spots (thousands)")
        ax.set_ylabel("Wall time (s)")
        ax.set_title("Sparse time & memory (5k–200k)", pad=7, fontsize=6.6)
        ax.grid(True, which="major", linestyle="-", alpha=0.75)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.74), fontsize=4.35, handlelength=0.95, labelspacing=0.25, markerscale=0.72)
        p_f = save_panel(fig, tmp / "f4f.pdf")

        ws_c = gal_npz["xenium_rep1_ws__coords"]
        ws_gt = gal_npz["xenium_rep1_ws__y_true"]
        ws_gp = _hungarian_align(ws_gt, gal_npz["xenium_rep1_ws__GraphPCA__kmeans"])
        ws_bk = _hungarian_align(ws_gt, ws_r1_bk_npz["kmeans"])
        ws_in = _hungarian_align(ws_gt, ws_r1_in_npz["kmeans"])
        ws_rm = _hungarian_align(ws_gt, ws_r1_rm_npz["kmeans"])
        ws_doms = gal_meta["xenium_rep1_ws__domains"]
        ws_pal = _xenium_ws_palette()
        roi_c = gal_npz["xenium_rep1_roi__coords"]
        rx0, rx1 = float(roi_c[:, 0].min()), float(roi_c[:, 0].max())
        ry0, ry1 = float(roi_c[:, 1].min()), float(roi_c[:, 1].max())
        zoom_mask = (ws_c[:, 0] >= rx0) & (ws_c[:, 0] <= rx1) & (ws_c[:, 1] >= ry0) & (ws_c[:, 1] <= ry1)

        def _r1_km(meth: str) -> tuple[float, float]:
            sub = [r for r in ws_g5 if r["slide"] == "Xenium_Rep1_WS" and r["method"] == meth and r["protocol"] == "kmeans_oracle_k"]
            return float(np.mean([float(r["macro"]) for r in sub])), float(np.mean([float(r["ari"]) for r in sub]))

        r1_gp_f1, r1_gp_ari = _r1_km("GraphPCA")
        r1_bk_f1, r1_bk_ari = _r1_km("BANKSY_0.2")
        r1_in_f1, r1_in_ari = _r1_km("Initial")
        r1_rm_f1, r1_rm_ari = _r1_km("REALM")

        fig, axes = plt.subplots(1, 6, figsize=(7.45, 1.46), gridspec_kw={"width_ratios": [1.18, 1.18, 1.18, 1.18, 1.18, 0.94], "wspace": 0.045})
        panels_ws = [
            (ws_c, ws_gt, "Rep1 GT\n(158k, K=17)", False, True),
            (ws_c, ws_gp, f"GraphPCA\nF1={r1_gp_f1:.2f}, ARI={r1_gp_ari:.2f}", False, False),
            (ws_c, ws_bk, f"BANKSY 0.2\nF1={r1_bk_f1:.2f}, ARI={r1_bk_ari:.2f}", False, False),
            (ws_c, ws_in, f"Initial (ablation)\nF1={r1_in_f1:.2f}, ARI={r1_in_ari:.2f}", False, False),
            (ws_c, ws_rm, f"REALM ({ws_t1:.0f} s)\nF1={r1_rm_f1:.2f}, ARI={r1_rm_ari:.2f}", True, True),
            (ws_c[zoom_mask], ws_rm[zoom_mask], "ROI zoom\n(REALM)", True, False),
        ]
        for idx, (pts_xy, lbls, ttl, is_blue, draw_box) in enumerate(panels_ws):
            ax_w = axes[idx]
            pt_s = 0.055 if idx < 5 else 0.58
            ax_w.scatter(pts_xy[:, 0], pts_xy[:, 1], c=[ws_pal[int(v) % len(ws_pal)] for v in lbls], s=pt_s, linewidths=0, rasterized=True)
            if draw_box:
                rect = patches.Rectangle((rx0, ry0), rx1 - rx0, ry1 - ry0, linewidth=0.75, edgecolor=INK, facecolor="none", linestyle="--")
                ax_w.add_patch(rect)
            ax_w.invert_yaxis()
            ax_w.set_aspect("equal", adjustable="box")
            ax_w.set_xticks([])
            ax_w.set_yticks([])
            for sp in ax_w.spines.values():
                sp.set_visible(idx == 5)
                if idx == 5:
                    sp.set_linewidth(0.65)
                    sp.set_linestyle("--")
                    sp.set_edgecolor(INK)
            if idx == 3:
                ax_w.plot([-0.03, -0.03], [0.02, 0.98], transform=ax_w.transAxes, color="#94A3B8", linestyle="--", linewidth=0.65, clip_on=False)
            ax_w.set_title(ttl, fontsize=5.35, color=BLUE_MAIN if is_blue else INK, fontweight="bold" if is_blue else "normal", pad=2.2)
        fig.subplots_adjust(bottom=0.25)
        ws_short = [
            d.replace("_Cells", "").replace("Invasive_Tumor", "Inv. Tumor").replace("Prolif_Inv. Tumor", "Prolif. Tumor")
            .replace("Macrophages_", "Mac").replace("Myoepi_", "Myo-").replace("Perivascular-Like", "Perivasc.")
            .replace("Endothelial", "Endo").replace("Stromal", "Stroma").replace("_", " ")
            for d in ws_doms
        ]
        ws_handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=ws_pal[i % len(ws_pal)], markersize=3.4, label=ws_short[i]) for i in range(len(ws_short))]
        fig.legend(handles=ws_handles, frameon=False, loc="lower center", bbox_to_anchor=(0.50, -0.02), ncol=9, fontsize=4.65, handletextpad=0.14, columnspacing=0.45, labelspacing=0.18)
        p_g = save_panel(fig, tmp / "f4g.pdf")

        x_left, x_right = 5.5, 180.5
        w_full = x_right - x_left
        h_r1, [(x_a, w_a), (x_b, w_b), (x_c, w_c)] = layout_equal_height_row([p_a, p_b, p_c], x_left=x_left, x_right=x_right, gap_col=5.6)
        h_r2, [(x_d, w_d), (x_e, w_e), (x_f, w_f)] = layout_equal_height_row([p_d, p_e, p_f], x_left=x_left, x_right=x_right, gap_col=5.6)
        h_r3 = w_full * measure_aspect(p_g)
        m_top, m_bot, gap_row = 2.2, 1.8, 3.6
        total_h = math.ceil(m_top + h_r1 + gap_row + h_r2 + gap_row + h_r3 + m_bot)
        y1 = total_h - m_top
        y2 = y1 - h_r1 - gap_row
        y3 = y2 - h_r2 - gap_row

        assemble_pdf_figure(
            stem="fig4",
            page=(183.0, float(total_h)),
            panels=[
                PdfPanel("a", x_a, y1, w_a, p_a, label_x=x_a - 3.6, label_y=y1),
                PdfPanel("b", x_b, y1, w_b, p_b, label_x=x_b - 3.6, label_y=y1),
                PdfPanel("c", x_c, y1, w_c, p_c, label_x=x_c - 3.6, label_y=y1),
                PdfPanel("d", x_d, y2, w_d, p_d, label_x=x_d - 3.6, label_y=y2),
                PdfPanel("e", x_e, y2, w_e, p_e, label_x=x_e - 3.6, label_y=y2),
                PdfPanel("f", x_f, y2, w_f, p_f, label_x=x_f - 3.6, label_y=y2),
                PdfPanel("g", x_left, y3, w_full, p_g, label_x=x_left - 3.6, label_y=y3),
            ],
            out_dir=out_dir,
        )


def main() -> None:
    setup_arial()
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
    build_fig4(Path(os.environ.get("REALM_OUT_DIR", str(ROOT / "results"))), out_dir)


if __name__ == "__main__":
    main()
