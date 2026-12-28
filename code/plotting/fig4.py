import os
import math
import sys
import tempfile
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import TwoSlopeNorm
import matplotlib.lines as mlines
import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "functions"))

from thisplot import PdfPanel, assemble_pdf_figure, layout_equal_height_row
from style import (
    BLUE_LIGHT,
    BLUE_MAIN,
    COHORT_COLORS,
    GRAY_DARK,
    GRAY_LIGHT,
    GRID,
    INK,
    METHOD_COLORS,
    MUTED,
    NAVY,
    ORANGE,
    PURPLE,
    RED,
    TEAL,
    TEAL_LIGHT,
    read_tsv,
    save_panel,
    setup_arial,
)


def _load_her2_h1_edge_map(mech_dir: Path, uni_dir: Path):
    hist_dir = mech_dir / "histology"
    ed = np.load(uni_dir / "viz_her2_h1_spatial_edge_delta.npz")
    maps = np.load(uni_dir / "viz_fig3_fig4_maps.npz")
    sel = pd.read_table(hist_dir / "her2_h1_selection.tsv").dropna(
        subset=["x", "y", "pixel_x", "pixel_y"]
    )
    lbl = pd.read_table(hist_dir / "her2_h1_labeled_coordinates.tsv").dropna(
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
    c_raw = maps["HER2_H1__coords"]
    y_h1 = maps["HER2_H1__y_true"]
    Ac = np.column_stack([c_raw[:, 0], c_raw[:, 1], np.ones(len(c_raw))])
    coords = np.column_stack([Ac @ bx, Ac @ by])
    im = Image.open(hist_dir / "her2_h1_raw.jpg").convert("RGB")
    w, h = im.size
    span = max(float(np.ptp(coords[:, 0])), float(np.ptp(coords[:, 1])))
    pad = 0.045 * span
    x0 = max(0, int(math.floor(coords[:, 0].min() - pad)))
    x1 = min(w, int(math.ceil(coords[:, 0].max() + pad)))
    y0 = max(0, int(math.floor(coords[:, 1].min() - pad)))
    y1 = min(h, int(math.ceil(coords[:, 1].max() + pad)))
    crop = im.crop((x0, y0, x1, y1))
    cw, ch = crop.size
    sc = min(1.0, 560 / float(max(cw, ch)))
    if sc < 1.0:
        crop = crop.resize(
            (max(1, int(round(cw * sc))), max(1, int(round(ch * sc)))), Image.LANCZOS
        )
    arr = np.asarray(crop, dtype=np.float32) / 255.0
    faded = 0.58 + 0.42 * arr
    return faded, coords, (float(x0), float(x1), float(y1), float(y0)), ed, y_h1


def build_fig4(res_root: Path, out_dir: Path) -> None:
    mech_dir = res_root / "mechanism_biology"
    audit_dir = res_root / "audit_verification"
    uni_dir = res_root / "unified_g5"

    purif = read_tsv(mech_dir / "phase5_edge_purif_controlled.tsv")
    f2a_df = pd.read_table(uni_dir / "viz_fig2a_trajectories.tsv")
    hb_ew = np.load(uni_dir / "viz_hbrc1_edge_weights.npz")
    s5_df = pd.read_table(uni_dir / "summary_tableS5.tsv").set_index("method")
    p1_edges = pd.read_table(uni_dir / "part1_core_edges.tsv")
    p1_scores = pd.read_table(uni_dir / "part1_core_g5_scores.tsv")
    traj30 = pd.read_table(uni_dir / "part2b_traj_30round.tsv")

    with tempfile.TemporaryDirectory(prefix="realm_fig4_") as td:
        tmp = Path(td)

        # 2a: Paired edge separation (A_e)
        fig, ax = plt.subplots(figsize=(2.75, 1.54))
        for smp, m, lbl, col, ls, mk in [
            (
                "hbrc1_visium_blockA_sec1",
                "full_adaptive",
                "HBRC1 REALM",
                COHORT_COLORS["HBRC1"],
                "-",
                "o",
            ),
            (
                "hbrc1_visium_blockA_sec1",
                "edge_basis",
                "HBRC1 Edge+basis",
                "#E5AE83",
                "--",
                "s",
            ),
            (
                "her2st_H1",
                "full_adaptive",
                "HER2 H1 REALM",
                COHORT_COLORS["HER2st"],
                "-",
                "^",
            ),
            ("her2st_H1", "centroid_r0", "HER2 H1 Centroid", TEAL, "-.", "v"),
            ("her2st_H1", "edge_basis", "HER2 H1 Edge+basis", BLUE_LIGHT, ":", "d"),
        ]:
            sub = f2a_df[(f2a_df["sample"] == smp) & (f2a_df["method"] == m)]
            g = sub.groupby("iteration")["auroc_e"]
            its = g.mean().index.to_numpy()
            means = g.mean().to_numpy()
            sds = g.std(ddof=1).to_numpy()
            ax.plot(
                its,
                means,
                color=col,
                linestyle=ls,
                marker=mk,
                markersize=3.0,
                markeredgecolor="white",
                markeredgewidth=0.35,
                linewidth=1.30,
                label=lbl,
            )
            ax.fill_between(
                its, means - sds, means + sds, color=col, alpha=0.14, linewidth=0
            )
        t_fin = int(f2a_df["iteration"].max())
        null95 = float(
            np.mean(
                [float(r["expr_null_p95"]) for r in purif if r["dataset"] == "HBRC1"]
            )
        )
        ax.text(
            0.98,
            0.03,
            f"HBRC1 null p95 = {null95:.2f}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=5.1,
            color=MUTED,
            style="italic",
        )
        ax.set_ylim(0.542, 0.758)
        ax.set_yticks([0.55, 0.60, 0.65, 0.70, 0.75])
        ax.set_xticks(range(t_fin + 1))
        ax.tick_params(labelsize=5.6)
        ax.set_xlabel("Iteration $t$ (same 5 seeds)", fontsize=6.3)
        ax.set_ylabel("Within vs cross AUROC", fontsize=6.3)
        ax.set_title("Paired edge separation ($A_e$)", pad=6, fontsize=6.8)
        ax.grid(True, linestyle="-", alpha=0.8)
        ax.set_axisbelow(True)
        ax.legend(
            frameon=False,
            loc="lower right",
            bbox_to_anchor=(1.01, 0.13),
            ncol=1,
            fontsize=5.0,
            handlelength=1.0,
            handletextpad=0.32,
            labelspacing=0.16,
            markerscale=0.80,
        )
        p_a = save_panel(fig, tmp / "f2a.pdf")

        # 2b: HER2 H1 spatial edge change (clean layered alpha so boundary cuts pop cleanly)
        faded, coords, (x0, x1, y1, y0), ed, y_h1 = _load_her2_h1_edge_map(
            mech_dir, uni_dir
        )
        src, dst, fc = ed["src"], ed["dst"], ed["log2_fc"]
        same_h1 = y_h1[src] == y_h1[dst]
        w_med = float(np.median(fc[same_h1]))
        c_med = float(np.median(fc[~same_h1]))
        h1_s_sub = f2a_df[
            (f2a_df["sample"] == "her2st_H1") & (f2a_df["method"] == "full_adaptive")
        ]
        s0_auc = float(h1_s_sub[h1_s_sub["iteration"] == 0]["auroc_s"].mean())
        s7_auc = float(h1_s_sub[h1_s_sub["iteration"] == t_fin]["auroc_s"].mean())
        fig, ax = plt.subplots(figsize=(2.75, 1.54))
        ax.imshow(faded, extent=(x0, x1, y1, y0), interpolation="bilinear", zorder=0)
        norm = TwoSlopeNorm(vmin=-0.9, vcenter=0.0, vmax=0.45)
        cmap_rb = plt.cm.RdBu
        order = np.argsort(np.abs(fc))
        segs = np.stack([coords[src[order]], coords[dst[order]]], axis=1)
        vals = np.clip(fc[order], -0.9, 0.45)
        abs_v = np.abs(vals)
        rgba = cmap_rb(norm(vals))
        # Soften weak near-zero edges so strong cross-boundary suppression & within-domain reinforcement stand out clearly
        rgba[:, 3] = np.where(
            abs_v < 0.16, 0.22, np.clip(0.32 + 0.68 * (abs_v / 0.70), 0.32, 0.96)
        )
        lws = np.where(
            abs_v < 0.16, 0.42, 0.58 + 0.85 * np.clip(abs_v / 0.80, 0.0, 1.0)
        )
        lc = LineCollection(segs, colors=rgba, linewidths=lws, zorder=2)
        ax.add_collection(lc)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(0.45)
        ax.set_title("HER2 H1 spatial edge change ($A_s$)", pad=6, fontsize=6.7)
        ax.text(
            0.50,
            -0.045,
            f"Within med {w_med:+.2f}, cross {c_med:+.2f} (AUROC {s0_auc:.3f}\u2192{s7_auc:.3f})",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=5.15,
            color=INK,
        )
        sm = plt.cm.ScalarMappable(cmap=cmap_rb, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(
            sm, ax=ax, fraction=0.032, pad=0.035, shrink=0.46, aspect=13
        )
        cbar.outline.set_linewidth(0.45)
        cbar.outline.set_edgecolor("#475569")
        cbar.set_ticks([-0.8, 0.0, 0.4])
        cbar.ax.tick_params(labelsize=5.05, length=1.8, width=0.45, pad=1.6)
        cbar.ax.set_title(
            f"$\\log_2(A_s^{{({t_fin})}}/A_s^{{(0)}})$",
            fontsize=5.1,
            pad=3.2,
            loc="left",
            color=INK,
        )
        p_b = save_panel(fig, tmp / "f2b.pdf")

        # 2c: HBRC1 edge-weight split
        fig, ax = plt.subplots(figsize=(2.55, 1.54))
        hb_tr = f2a_df[
            (f2a_df["sample"] == "hbrc1_visium_blockA_sec1")
            & (f2a_df["method"] == "full_adaptive")
        ]
        pairs = [
            (
                "ae0",
                "$A_e$\n$t$=0",
                float(hb_tr[hb_tr["iteration"] == 0]["auroc_e"].mean()),
            ),
            (
                "ae7",
                f"$A_e$\n$t$={t_fin}",
                float(hb_tr[hb_tr["iteration"] == t_fin]["auroc_e"].mean()),
            ),
            (
                "as0",
                "$A_s$\n$t$=0",
                float(hb_tr[hb_tr["iteration"] == 0]["auroc_s"].mean()),
            ),
            (
                "as7",
                f"$A_s$\n$t$={t_fin}",
                float(hb_tr[hb_tr["iteration"] == t_fin]["auroc_s"].mean()),
            ),
        ]
        pos_in, pos_cr, data_in, data_cr, aurocs = [], [], [], [], []
        for idx, (k, _, auc) in enumerate(pairs):
            w_in = hb_ew[f"{k}_within"]
            w_cr = hb_ew[f"{k}_cross"]
            med = float(np.median(np.concatenate([w_in, w_cr]))) + 1e-12
            data_in.append(np.clip(w_in / med, 0.0, 3.0))
            data_cr.append(np.clip(w_cr / med, 0.0, 3.0))
            pos_in.append(idx * 2.2)
            pos_cr.append(idx * 2.2 + 0.72)
            aurocs.append(auc)
        whisk_kw = {"color": GRAY_DARK, "linewidth": 0.65}
        bp1 = ax.boxplot(
            data_in,
            positions=pos_in,
            widths=0.56,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": INK, "linewidth": 0.9},
            whiskerprops=whisk_kw,
            capprops=whisk_kw,
        )
        bp2 = ax.boxplot(
            data_cr,
            positions=pos_cr,
            widths=0.56,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": INK, "linewidth": 0.9},
            whiskerprops=whisk_kw,
            capprops=whisk_kw,
        )
        for b in bp1["boxes"]:
            b.set_facecolor(BLUE_MAIN)
            b.set_edgecolor(GRAY_DARK)
            b.set_alpha(0.85)
            b.set_linewidth(0.45)
        for b in bp2["boxes"]:
            b.set_facecolor(ORANGE)
            b.set_edgecolor(GRAY_DARK)
            b.set_alpha(0.80)
            b.set_linewidth(0.45)
        for idx, auc in enumerate(aurocs):
            ax.text(
                idx * 2.2 + 0.36,
                3.08,
                f"{auc:.3f}",
                ha="center",
                va="bottom",
                fontsize=5.6,
                color=NAVY,
                fontweight="bold",
            )
        ax.text(
            2 * 2.2 + 0.36,
            0.70,
            "uniform",
            ha="center",
            va="top",
            fontsize=5.0,
            color=MUTED,
            style="italic",
        )
        ax.set_xticks([idx * 2.2 + 0.36 for idx in range(len(pairs))])
        ax.set_xticklabels([p[1] for p in pairs], fontsize=5.8)
        ax.tick_params(axis="y", labelsize=5.6)
        ax.set_ylim(0.0, 3.60)
        ax.set_ylabel("Edge weight ($w$ / med.)", fontsize=6.2)
        ax.set_title("HBRC1 edge-weight split (AUROC)", pad=6, fontsize=6.7)
        ax.grid(axis="y", linestyle="-", alpha=0.8)
        ax.set_axisbelow(True)
        ax.legend(
            [bp1["boxes"][0], bp2["boxes"][0]],
            ["Within-domain", "Cross-boundary"],
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.50, -0.22),
            ncol=2,
            fontsize=5.15,
            handlelength=0.70,
            handleheight=0.60,
            handletextpad=0.28,
            columnspacing=0.60,
        )
        p_c = save_panel(fig, tmp / "f2c.pdf")

        # Row 2 (3 compact balanced panels): 2d Mechanistic ablations + 2e 30-round trajectory + 2f Cross-platform trajectory
        fig, ax1 = plt.subplots(figsize=(2.80, 1.66))
        m_ord = [
            "Initial",
            "Fixed_v1",
            "Uncoupled",
            "Edge_basis",
            "Frozen_P0",
            "Centroid",
            "REALM",
        ]
        m_lbl = [
            "Initial ($t$=0)",
            "Fixed (0.6, 3.5)",
            "Uncoupled ($\\beta$=0)",
            "Edge + basis",
            "Frozen $P^{(0)}$",
            "Centroid ($r$=0)",
            "REALM (adaptive)",
        ]
        m_col = [GRAY_DARK, ORANGE, "#66B2A0", TEAL_LIGHT, "#4B8BBE", TEAL, BLUE_MAIN]
        y = np.arange(len(m_ord))
        init_auc = float(s5_df.loc["Initial", "AUROCe_10"])
        ax1.axvline(init_auc, color=MUTED, linestyle="--", linewidth=0.8, zorder=1)
        ax1.axhline(0.5, color="#CBD5E1", linestyle="--", linewidth=0.7, zorder=1)
        for i, m in enumerate(m_ord):
            av = float(s5_df.loc[m, "AUROCe_10"])
            cv = float(s5_df.loc[m, "Ce_10"])
            is_rm = m == "REALM"
            ax1.plot(
                [init_auc, av],
                [y[i], y[i]],
                color=m_col[i],
                linewidth=2.6 if is_rm else 1.95,
                solid_capstyle="round",
                zorder=2,
            )
            ax1.scatter(
                av,
                y[i],
                s=34 if is_rm else 23,
                color=m_col[i],
                edgecolors="white",
                linewidths=0.55,
                zorder=3,
            )
            ax1.text(
                av + 0.0030,
                y[i],
                f"{av:.3f}",
                va="center",
                ha="left",
                fontsize=5.1,
                color=BLUE_MAIN if is_rm else INK,
                fontweight="bold" if is_rm else "normal",
            )
            ax1.text(
                0.678,
                y[i],
                f"{cv:.1f}%",
                va="center",
                ha="left",
                fontsize=5.1,
                color=BLUE_MAIN if is_rm else MUTED,
                fontweight="bold" if is_rm else "normal",
            )
        ax1.text(
            0.678,
            len(m_ord) - 0.34,
            "Cross wt",
            va="bottom",
            ha="left",
            fontsize=5.15,
            color=MUTED,
            style="italic",
        )
        ax1.set_yticks(y)
        ax1.set_yticklabels(m_lbl, fontsize=5.4)
        ax1.get_yticklabels()[6].set_fontweight("bold")
        ax1.get_yticklabels()[6].set_color(BLUE_MAIN)
        ax1.set_xlim(0.550, 0.710)
        ax1.set_xticks([0.56, 0.60, 0.64, 0.68])
        ax1.tick_params(axis="x", labelsize=5.4)
        ax1.set_ylim(-0.6, len(m_ord) - 0.10)
        ax1.tick_params(axis="y", length=0)
        ax1.spines["left"].set_visible(False)
        ax1.set_xlabel("Expression-edge AUROC", fontsize=6.0)
        ax1.set_title("Mechanistic ablations (10 donors)", fontsize=6.5, pad=6)
        ax1.grid(axis="x", linestyle="-", alpha=0.8)
        ax1.grid(axis="y", linewidth=0.4, color=GRID)
        ax1.set_axisbelow(True)
        p_d = save_panel(fig, tmp / "f2d.pdf")

        # 2e: 30-round stability trajectory
        nc10 = [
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
        tr_nc = traj30[traj30["donor"].isin(nc10)].copy()
        tr_nc["t"] = tr_nc["round"]
        tr_agg = (
            tr_nc.groupby(["t", "donor", "sample"])[["auroc_e", "auto_f1", "k", "ce"]]
            .mean()
            .groupby(["t", "donor"])
            .mean()
            .groupby("t")
            .mean()
            .sort_index()
        )
        t_def = t_fin
        auc_def = float(tr_agg.loc[t_def, "auroc_e"])

        fig, (ax_top, ax_bot) = plt.subplots(
            2,
            1,
            figsize=(2.48, 1.66),
            sharex=True,
            gridspec_kw={"hspace": 0.16, "height_ratios": [1.05, 1.0]},
        )
        its = tr_agg.index.to_numpy()
        aucs = tr_agg["auroc_e"].to_numpy()
        f1s = tr_agg["auto_f1"].to_numpy()
        ks = tr_agg["k"].to_numpy()
        ces = 100.0 * tr_agg["ce"].to_numpy()

        ax_top.axvspan(0, t_def, color=BLUE_MAIN, alpha=0.06, zorder=0)
        ax_top.axvline(t_def, color=RED, linestyle=":", linewidth=0.95, zorder=1)
        ax_top.plot(
            its,
            aucs,
            color=BLUE_MAIN,
            marker="o",
            markersize=2.8,
            markeredgecolor="white",
            markeredgewidth=0.35,
            linewidth=1.30,
            label="Edge AUROC",
        )
        ax_top.plot(
            its,
            f1s,
            color=TEAL,
            marker="s",
            markersize=2.5,
            markeredgecolor="white",
            markeredgewidth=0.35,
            linewidth=1.20,
            linestyle="--",
            label="Auto F1",
        )
        ax_top.text(
            t_def + 0.9,
            0.562,
            f"$t$={t_def} ({auc_def:.3f})",
            fontsize=5.0,
            color=RED,
            va="center",
            fontweight="bold",
        )
        ax_top.set_ylabel("AUROC / F1", fontsize=5.8)
        ax_top.set_ylim(0.38, 0.715)
        ax_top.set_yticks([0.40, 0.50, 0.60, 0.70])
        ax_top.tick_params(axis="y", labelsize=5.3)
        ax_top.set_title("30-round stability (10 donors)", fontsize=6.5, pad=6)
        ax_top.grid(True, linestyle="-", alpha=0.75)
        ax_top.set_axisbelow(True)
        ax_top.spines["bottom"].set_visible(False)
        ax_top.tick_params(axis="x", which="both", length=0)
        ax_top.legend(
            frameon=False,
            loc="center right",
            bbox_to_anchor=(1.01, 0.50),
            ncol=1,
            fontsize=5.1,
            handlelength=0.95,
            handletextpad=0.25,
            labelspacing=0.14,
            markerscale=0.78,
        )

        ax_bot.axvspan(0, t_def, color=BLUE_MAIN, alpha=0.06, zorder=0)
        ax_bot.axvline(t_def, color=RED, linestyle=":", linewidth=0.95, zorder=1)
        lb1 = ax_bot.plot(
            its,
            ks,
            color=ORANGE,
            marker="^",
            markersize=2.8,
            markeredgecolor="white",
            markeredgewidth=0.35,
            linewidth=1.25,
            label="Clusters $K$",
        )
        ax_bot.set_ylabel("Clusters $K$", color=ORANGE, fontsize=5.7)
        ax_bot.tick_params(axis="y", colors=ORANGE, labelsize=5.3)
        ax_bot.set_ylim(3.5, max(12.2, float(ks.max()) + 1.0))
        ax_bot.set_yticks([4, 8, 12])
        ax_bot.tick_params(axis="x", labelsize=5.4)
        ax_bot.set_xlabel("Iteration round $t$", fontsize=6.0)
        ax_bot.set_xlim(-0.8, 30.8)
        ax_bot.grid(True, linestyle="-", alpha=0.75)
        ax_bot.set_axisbelow(True)
        ax_bot2 = ax_bot.twinx()
        lb2 = ax_bot2.plot(
            its,
            ces,
            color=GRAY_DARK,
            marker="d",
            markersize=2.4,
            markeredgecolor="white",
            markeredgewidth=0.35,
            linewidth=1.10,
            linestyle=":",
            label="$C_e$ (%)",
        )
        ax_bot2.set_ylabel("$C_e$ (%)", color=GRAY_DARK, fontsize=5.6)
        ax_bot2.tick_params(axis="y", colors=GRAY_DARK, labelsize=5.3)
        ax_bot2.set_ylim(
            min(27.0, float(ces.min()) - 1.0), max(36.5, float(ces.max()) + 1.5)
        )
        ax_bot2.set_yticks([28, 32, 36])
        ax_bot2.spines["top"].set_visible(False)
        ax_bot2.spines["right"].set_visible(True)
        ax_bot2.spines["right"].set_color(GRAY_DARK)
        ax_bot2.spines["right"].set_linewidth(0.55)
        lbs = lb1 + lb2
        ax_bot.legend(
            lbs,
            [l.get_label() for l in lbs],
            frameon=False,
            loc="center right",
            bbox_to_anchor=(1.01, 0.54),
            ncol=2,
            fontsize=5.1,
            handlelength=0.88,
            handletextpad=0.22,
            columnspacing=0.48,
            markerscale=0.78,
        )
        p_e = save_panel(fig, tmp / "f2e.pdf")

        # 2f: 6-cohort unified G5 trajectories
        e_coh = (
            p1_edges.groupby(["cohort", "donor", "sample", "method"])["auroc_e"]
            .mean()
            .groupby(["cohort", "donor", "method"])
            .mean()
            .groupby(["cohort", "method"])
            .mean()
        )
        f_coh = (
            p1_scores[p1_scores["protocol"] == "auto_leiden"]
            .groupby(["cohort", "donor", "sample", "method"])["macro"]
            .mean()
            .groupby(["cohort", "donor", "method"])
            .mean()
            .groupby(["cohort", "method"])
            .mean()
        )

        fig, ax = plt.subplots(figsize=(2.82, 1.66))
        chain = ["Initial", "Edge_basis", "Centroid", "REALM"]
        stages = [
            ("Initial", "Initial", "o", 20),
            ("Edge_basis", "Edge+basis", "^", 22),
            ("Centroid", "Centroid", "v", 22),
            ("REALM", "REALM", "s", 28),
        ]
        cohorts_2f = [
            ("STARmap", "STARmap", COHORT_COLORS["STARmap"], (8, 1), "left"),
            ("HBRC1", "HBRC1", COHORT_COLORS["HBRC1"], (5, 2), "left"),
            ("XeniumROI", "Xenium ROI", COHORT_COLORS["XeniumROI"], (-5, 6), "right"),
            ("HER2st", "HER2st (8)", COHORT_COLORS["HER2st"], (-5, 8), "right"),
            (
                "DLPFC_noncal",
                "DLPFC (8)",
                COHORT_COLORS["DLPFC_noncal"],
                (5, -11),
                "left",
            ),
            ("MouseBrain", "MouseBrain", COHORT_COLORS["MouseBrain"], (5, 0), "left"),
        ]
        for ckey, clbl, col, end_off, ha_mode in cohorts_2f:
            cx = [float(e_coh.loc[(ckey, m)]) for m in chain]
            cy = [float(f_coh.loc[(ckey, m)]) for m in chain]
            ax.plot(
                cx, cy, color=col, linestyle="-", linewidth=1.20, alpha=0.88, zorder=3
            )
            fx = float(e_coh.loc[(ckey, "Fixed_v1")])
            fy = float(f_coh.loc[(ckey, "Fixed_v1")])
            ax.plot(
                [fx, cx[-1]],
                [fy, cy[-1]],
                color=col,
                linestyle="--",
                linewidth=0.80,
                alpha=0.60,
                zorder=2,
            )
            ax.scatter(
                fx,
                fy,
                s=20,
                color="white",
                edgecolors=col,
                marker="X",
                linewidths=0.80,
                zorder=4,
            )
            for m, _, mk, sz in stages:
                xv, yv = float(e_coh.loc[(ckey, m)]), float(f_coh.loc[(ckey, m)])
                is_end = m == "REALM"
                ax.scatter(
                    xv,
                    yv,
                    s=sz + (5 if is_end else 0),
                    color=col if is_end else "white",
                    edgecolors="white" if is_end else col,
                    marker=mk,
                    linewidths=0.55 if is_end else 0.90,
                    zorder=5 if is_end else 4,
                )
                if is_end:
                    ax.scatter(
                        xv,
                        yv,
                        s=sz + 9,
                        facecolors="none",
                        edgecolors=col,
                        marker=mk,
                        linewidths=0.70,
                        zorder=4,
                    )
            ax.annotate(
                clbl,
                (cx[-1], cy[-1]),
                xytext=end_off,
                textcoords="offset points",
                fontsize=5.1,
                color=col,
                fontweight="bold",
                ha=ha_mode,
                va="center",
            )
        ax.set_xlim(0.455, 0.795)
        ax.set_ylim(0.180, 0.815)
        ax.set_xticks([0.48, 0.56, 0.64, 0.72])
        ax.set_yticks([0.20, 0.40, 0.60, 0.80])
        ax.tick_params(labelsize=5.4)
        ax.set_xlabel("Expression-edge AUROC", fontsize=6.0)
        ax.set_ylabel("Auto Macro-F1", fontsize=6.0)
        ax.set_title("Cross-platform trajectory (6 cohorts)", pad=6, fontsize=6.5)
        ax.grid(True, linestyle="-", alpha=0.8)
        ax.set_axisbelow(True)
        stage_handles = [
            mlines.Line2D(
                [],
                [],
                color=GRAY_DARK,
                marker="o",
                mfc="white",
                mec=GRAY_DARK,
                ls="none",
                ms=3.0,
                label="Initial",
            ),
            mlines.Line2D(
                [],
                [],
                color=GRAY_DARK,
                marker="X",
                mfc="white",
                mec=GRAY_DARK,
                ls="--",
                lw=0.70,
                ms=3.1,
                label="Fixed (0.6/3.5)",
            ),
            mlines.Line2D(
                [],
                [],
                color=GRAY_DARK,
                marker="^",
                mfc="white",
                mec=GRAY_DARK,
                ls="none",
                ms=3.1,
                label="Edge+basis",
            ),
            mlines.Line2D(
                [],
                [],
                color=GRAY_DARK,
                marker="v",
                mfc="white",
                mec=GRAY_DARK,
                ls="none",
                ms=3.1,
                label="Centroid",
            ),
            mlines.Line2D(
                [],
                [],
                color=GRAY_DARK,
                marker="s",
                mfc=GRAY_DARK,
                mec="white",
                ls="none",
                ms=3.2,
                label="REALM",
            ),
        ]
        ax.legend(
            handles=stage_handles,
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.48, -0.25),
            ncol=3,
            fontsize=5.1,
            handlelength=0.80,
            columnspacing=0.46,
            handletextpad=0.18,
            labelspacing=0.28,
        )
        p_f = save_panel(fig, tmp / "f2f.pdf")

        h1, [(xa, wa), (xb, wb), (xc, wc)] = layout_equal_height_row(
            [p_a, p_b, p_c], x_left=5.5, x_right=180.5, gap_col=5.2
        )
        h2, [(xd, wd), (xe, we), (xf, wf)] = layout_equal_height_row(
            [p_d, p_e, p_f], x_left=5.5, x_right=180.5, gap_col=5.0
        )
        m_top, m_bot, gap = 1.4, 1.2, 2.4
        total_h = math.ceil(m_top + h1 + gap + h2 + m_bot)
        y1 = total_h - m_top
        y2 = y1 - h1 - gap

        assemble_pdf_figure(
            stem="fig4",
            page=(183.0, float(total_h)),
            panels=[
                PdfPanel("a", xa, y1, wa, p_a, label_x=xa - 3.4, label_y=y1),
                PdfPanel("b", xb, y1, wb, p_b, label_x=xb - 3.4, label_y=y1),
                PdfPanel("c", xc, y1, wc, p_c, label_x=xc - 3.4, label_y=y1),
                PdfPanel("d", xd, y2, wd, p_d, label_x=xd - 3.4, label_y=y2),
                PdfPanel("e", xe, y2, we, p_e, label_x=xe - 3.4, label_y=y2),
                PdfPanel("f", xf, y2, wf, p_f, label_x=xf - 3.4, label_y=y2),
            ],
            out_dir=out_dir,
        )


def main() -> None:
    setup_arial()
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
    build_fig4(Path(os.environ.get("REALM_OUT_DIR", str(ROOT / "results"))), out_dir)


if __name__ == "__main__":
    main()
