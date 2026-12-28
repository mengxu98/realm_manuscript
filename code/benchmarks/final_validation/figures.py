from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
from scipy.spatial import cKDTree

base = Path(__file__).resolve().parents[3]
res_root = Path(os.environ.get("REALM_OUT_DIR", str(base / "results")))
d = res_root / "final_validation"
reg = res_root / "region_recovery"
out = Path(os.environ.get("REALM_FIG_OUT_DIR", str(base / "figures")))
out.mkdir(parents=True, exist_ok=True)
for f in Path("/System/Library/Fonts/Supplemental").glob("Arial*.ttf"):
    fm.fontManager.addfont(f)
fm.findfont("Arial", fallback_to_default=False)
ink = "#1F3447"
blue = "#1573AE"
orange = "#C15830"
teal = "#138372"
purple = "#7D5CA2"
grey = "#77838D"
light = "#DCE5EB"
colors = [
    blue,
    orange,
    teal,
    purple,
    "#DCAB41",
    "#488AA7",
    "#AC586C",
    "#54834A",
    "#9B7744",
    "#3B4F65",
]
plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.4,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.edgecolor": "#91A4B1",
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "legend.frameon": False,
        "axes.unicode_minus": False,
        "savefig.facecolor": "white",
    }
)


def read(name):
    return pd.read_table(d / (name + ".tsv"))


def finish(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(
            out / (name + "." + ext), dpi=480, bbox_inches="tight", pad_inches=0.055
        )
    plt.close(fig)


def label(ax, s, txt, x=-0.14):
    ax.text(
        x, 1.11, s, transform=ax.transAxes, va="bottom", fontweight="bold", fontsize=11
    )
    ax.text(
        0.01,
        1.11,
        txt,
        transform=ax.transAxes,
        va="bottom",
        fontweight="bold",
        fontsize=8.6,
    )


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=light, lw=0.55)
    ax.set_axisbelow(True)


def key(c, t, m="o"):
    return Line2D([], [], marker=m, mec="none", ms=5, mfc=c, color=c, lw=0, label=t)


def auto(a):
    return a[a["head"] == "leiden_estimated_k"]


def method():
    fig = plt.figure(figsize=(7.05, 3.48))
    gs = fig.add_gridspec(
        2,
        3,
        height_ratios=[1.1, 1],
        left=0.074,
        right=0.98,
        bottom=0.14,
        top=0.97,
        hspace=0.6,
        wspace=0.46,
    )
    top = fig.add_subplot(gs[0, :])
    top.axis("off")
    top.set(xlim=(-0.007, 1.007), ylim=(0, 1))

    def box(x, y, w, h, title, sub, c):
        top.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.004,rounding_size=.012",
                facecolor=c + "0C",
                edgecolor=c,
                lw=0.85,
            )
        )
        top.text(
            x + w / 2,
            y + h * 0.68,
            title,
            color=c,
            fontsize=8.1,
            ha="center",
            va="center",
            weight="bold",
        )
        top.text(x + w / 2, y + h * 0.30, sub, fontsize=7.4, ha="center", va="center")

    def arrow(a, b, c=grey):
        top.add_patch(
            FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, color=c, lw=0.85)
        )

    top.text(-0.042, 0.92, "a", weight="bold", fontsize=11)
    box(0.002, 0.57, 0.212, 0.36, "Expression + position", "15 + 6 neighbors", ink)
    box(0.264, 0.57, 0.205, 0.36, "Initial embedding", "Solve on fixed graphs", blue)
    box(0.518, 0.57, 0.210, 0.36, "Edge proposal", "Reweight existing edges", teal)
    box(0.78, 0.57, 0.218, 0.36, "Embedding + basis", "Sparse solve and rotation", teal)
    box(0.78, 0.018, 0.218, 0.36, "Local affine fits", "Ranks and memberships", teal)
    box(0.518, 0.018, 0.210, 0.36, "Energy check", "Accept or restore state", orange)
    box(0.264, 0.018, 0.205, 0.36, "Final embedding", "At most seven updates", blue)
    box(0.002, 0.018, 0.212, 0.36, "Clustering", "Estimated or supplied K", ink)
    for x, x2 in ((0.214, 0.264), (0.469, 0.518), (0.728, 0.78)):
        arrow((x, 0.75), (x2, 0.75))
        arrow((x2, 0.196), (x, 0.196))
    arrow((0.89, 0.57), (0.89, 0.38))
    arrow((0.623, 0.378), (0.623, 0.568), orange)
    top.text(0.635, 0.468, "Repeat", fontsize=7, va="center", color=orange)
    traj = read("trajectories")
    traj = traj[~traj.donor.isin(["Br5292", "HBRC1"])].copy()
    traj["rel"] = traj.energy / traj.groupby(["sample", "seed"]).energy.transform(
        "first"
    )
    ax = fig.add_subplot(gs[1, 0])
    for name, s in traj.groupby(["sample", "seed"]):
        ax.plot(s["iter"], s.rel, color="#C7D7E0", lw=0.55)
    agg = (
        traj.groupby(["donor", "sample", "iter"])
        .rel.mean()
        .groupby(level=[0, 2])
        .mean()
        .groupby(level=1)
        .mean()
    )
    ax.plot(agg.index, agg, color=blue, marker="o", ms=3, lw=1.4)
    label(ax, "b", "Relative energy", -0.23)
    t = pd.read_table(reg / "primary/trajectory.tsv").query("group=='historical'")
    for col, letter, title, fields in [
        (
            1,
            "c",
            "Recovery",
            [
                ("macro", "Macro F1", blue),
                ("strict12", "Small F1", teal),
                ("ari", "ARI", purple),
            ],
        ),
        (
            2,
            "d",
            "Partition errors (nats)",
            [("split", "Splitting", orange), ("merge", "Merging", teal)],
        ),
    ]:
        q = fig.add_subplot(gs[1, col])
        for field, tag, c in fields:
            q.plot(t.iteration, t[field], color=c, marker="o", lw=1.3, ms=3, label=tag)
        label(q, letter, title, -0.2)
        q.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.32),
            ncol=len(fields),
            columnspacing=0.65,
            handlelength=1.2,
            handletextpad=0.3,
        )
    for q in fig.axes[1:]:
        grid(q)
        q.set_xticks(range(8))
        q.set_xlabel("Accepted state", labelpad=2)
    finish(fig, "method")


def maps():
    fig = plt.figure(figsize=(7.05, 5.52))
    gs = fig.add_gridspec(
        3,
        5,
        left=0.07,
        right=0.98,
        top=0.93,
        bottom=0.08,
        height_ratios=[1, 1, 1.03],
        wspace=0.11,
        hspace=0.64,
    )
    for row, (stem, title) in enumerate(
        [("her2st_A1", "HER2st A1"), ("maynard_dlpfc_151669", "DLPFC 151669")]
    ):
        a = read("map_" + stem)
        ns = a.groupby("reference").name.first().to_dict()
        for col, (f, tag) in enumerate(
            [
                ("reference", "Annotation"),
                ("Initial", "Initial"),
                ("REALM", "REALM"),
                ("GraphPCA", "GraphPCA"),
                ("BANKSY_0.8", "BANKSY (0.8)"),
            ]
        ):
            ax = fig.add_subplot(gs[row, col])
            xy = a[["x", "y"]].values
            size = 6.5 if row == 0 else 1.08
            ax.scatter(
                xy[:, 0],
                -xy[:, 1],
                s=size,
                c=[colors[k] if k >= 0 else "#C5CBD0" for k in a[f]],
                lw=0,
                marker="o",
                rasterized=True,
            )
            ax.set_aspect("equal", adjustable="datalim")
            ax.axis("off")
            if row == 0:
                ax.set_title(
                    tag,
                    pad=6,
                    fontsize=8,
                    weight="bold",
                    color=blue if f == "REALM" else ink,
                )
            if col == 0:
                ax.text(
                    -0.23,
                    1.08,
                    "ab"[row],
                    transform=ax.transAxes,
                    fontsize=11,
                    weight="bold",
                )
                ax.text(
                    -0.1,
                    0.5,
                    title,
                    transform=ax.transAxes,
                    rotation=90,
                    ha="center",
                    va="center",
                    weight="bold",
                )
            k = len(np.unique(a[f if f == "reference" else "raw_" + f]))
            ax.text(
                0.5,
                -0.04,
                "K = " + str(k),
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=7.4,
            )
        handles = [
            key(colors[k], v.capitalize() if row == 0 else v) for k, v in ns.items()
        ] + [key("#C5CBD0", "Unmatched")]
        fig.legend(
            handles=handles,
            loc="upper center",
            ncol=len(handles),
            bbox_to_anchor=(0.51, 0.702 - row * 0.318),
            columnspacing=1.2,
            handlelength=0.7,
            handletextpad=0.45,
        )
    sub = gs[2, :].subgridspec(1, 3, wspace=0.44)
    data = auto(read("by_donor"))
    for j, (field, title) in enumerate(
        [
            ("strict12", "Small-domain F1"),
            ("split", "Split entropy (nats)"),
            ("merge", "Merge entropy (nats)"),
        ]
    ):
        ax = fig.add_subplot(sub[0, j])
        a = data.pivot(index="donor", columns="method", values=field)[
            ["Initial", "REALM"]
        ].dropna()
        for name, row in a.iterrows():
            c = purple if name.startswith("Br") else "#A3B7C3"
            ax.plot([0, 1], row.to_numpy(), "-o", color=c, lw=0.85, ms=3)
        ax.plot([0, 1], a.mean(), "-o", color=ink, lw=1.65, ms=4)
        ax.set_xticks([0, 1], ["Initial", "REALM"])
        ax.set_xlim(-0.22, 1.22)
        grid(ax)
        label(ax, "cde"[j], title, -0.19)
    fig.legend(
        handles=[key(purple, "DLPFC"), key("#A3B7C3", "HER2st"), key(ink, "Mean")],
        bbox_to_anchor=(0.51, -0.005),
        loc="lower center",
        ncol=3,
    )
    finish(fig, "maps")


def comparison():
    fig = plt.figure(figsize=(7.07, 3.57))
    gs = fig.add_gridspec(
        1,
        2,
        left=0.155,
        right=0.98,
        top=0.86,
        bottom=0.16,
        width_ratios=[1.13, 1],
        wspace=0.36,
    )
    a = read("summary")
    ax = fig.add_subplot(gs[0, 0])
    names = [
        "REALM",
        "Initial",
        "GraphPCA",
        "BANKSY_0.2",
        "BANKSY_0.8",
        "CellCharter_agg",
        "PCA",
        "GraphST",
        "SEDR",
        "STAGATE",
    ]
    tags = [
        "REALM",
        "Initial",
        "GraphPCA",
        "BANKSY (0.2)",
        "BANKSY (0.8)",
        "CC aggregation",
        "PCA",
        "GraphST",
        "SEDR",
        "STAGATE",
    ]
    h = ["leiden_estimated_k", "leiden_exact_k", "kmeans_oracle_k", "gmm_oracle_k"]
    mat = a.pivot(index="method", columns="head", values="macro").loc[names, h].values
    cm = LinearSegmentedColormap.from_list(
        "F1", ["#F3F7FA", "#BCD8EA", "#2276A2", "#134765"]
    )
    ax.imshow(mat, aspect="auto", cmap=cm, vmin=0.22, vmax=0.5)
    ax.spines[:].set_visible(False)
    ax.set_yticks(range(len(tags)), tags)
    ax.set_xticks(
        range(4), ["Estimated\nLeiden", "Target-K\nLeiden", "K-means", "Diag. GMM"]
    )
    ax.tick_params(length=0, pad=4)
    for (i, j), v in np.ndenumerate(mat):
        ax.text(
            j,
            i,
            f"{v:.3f}",
            ha="center",
            va="center",
            color="white" if v > 0.38 else ink,
            fontsize=7.6,
            fontweight="bold" if i == 0 else "normal",
        )
    label(ax, "a", "Macro F1 by clustering rule", -0.35)
    ax = fig.add_subplot(gs[0, 1])
    t = read("ablations_summary").set_index("method")
    extra = auto(a).set_index("method")
    for df, entries, c in [
        (
            t,
            [
                ("Initial", "Initial", 4, -10),
                ("REALM", "REALM", 5, 1),
                ("spatial", "Spatial graph", -62, 1),
                ("expr", "Expression graph", 4, -7),
            ],
            blue,
        ),
        (
            extra,
            [
                ("BANKSY_0.8", "BANKSY 0.8", -53, 4),
                ("BANKSY_0.2", "BANKSY 0.2", -53, -6),
                ("GraphPCA", "GraphPCA", 4, -3),
                ("PCA", "PCA", -11, 7),
                ("CellCharter_agg", "CC aggregation", 4, 1),
            ],
            grey,
        ),
    ]:
        for m, tag, dx, dy in entries:
            q = df.loc[m]
            color = orange if m == "REALM" else c
            ax.scatter(
                q.split,
                q.strict12,
                s=31 if m == "REALM" else 18,
                color=color,
                zorder=4,
                lw=0,
            )
            ax.annotate(
                tag,
                (q.split, q.strict12),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.1,
                weight="bold" if m == "REALM" else "normal",
                color=color,
            )
    ax.set(
        xlabel="Split entropy (nats)",
        ylabel="Small-domain F1",
        xlim=(0.61, 2.02),
        ylim=(0.125, 0.51),
    )
    grid(ax, "both")
    label(ax, "b", "Small domains and fragmentation", -0.23)
    finish(fig, "comparison")


def simulate():
    import math
    import tempfile

    sys.path.insert(0, str(base / "code" / "functions"))
    from thisplot import PdfPanel, assemble_pdf_figure, layout_equal_height_row
    from style import BLUE_MAIN, INK, MUTED, NAVY, ORANGE, TEAL, save_panel, setup_arial

    setup_arial()
    a = read("guard_sim_summary")
    data = read("guard_sim")
    idx = data.seed % 10000
    data["level"] = (idx // 100).astype(int)
    q = a.set_index(["sample", "target", "method"])
    g = read("guard_historical_summary")

    with tempfile.TemporaryDirectory(prefix="realm_figs5_") as td:
        tmp = Path(td)
        top_panels = []
        for j, (s, tag) in enumerate(
            [("S1", "One island"), ("S2", "Narrow strip"), ("S3", "Two islands")]
        ):
            fig, ax = plt.subplots(figsize=(2.32, 1.56))
            sub = data[(data["sample"] == s) & (data.target == "main")]
            for m, col, mk, lbl in [
                ("original", BLUE_MAIN, "o", "REALM"),
                ("scan", ORANGE, "s", "Check + local scan"),
            ]:
                grp = sub[sub["method"] == m].groupby("level").strict12
                med = grp.mean()
                q25 = grp.quantile(0.25)
                q75 = grp.quantile(0.75)
                ax.fill_between(range(6), q25, q75, color=col, alpha=0.14, linewidth=0)
                ax.plot(
                    range(6),
                    med,
                    f"-{mk}",
                    lw=1.25,
                    ms=3.2,
                    color=col,
                    markeredgecolor="white",
                    markeredgewidth=0.35,
                    label=lbl,
                )
            ax.set_xticks(range(6))
            ax.set_xticklabels(["6", "12", "25", "50", "125", "250"], fontsize=5.7)
            ax.set_ylim(-0.04, 1.04)
            ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
            ax.set_xlabel("Target size (spots)", fontsize=6.3)
            if j == 0:
                ax.set_ylabel("Small-domain F1 (mean, IQR)", fontsize=6.1)
                ax.legend(
                    frameon=False,
                    loc="upper left",
                    fontsize=5.1,
                    handlelength=1.15,
                    labelspacing=0.18,
                )
            ax.set_title(tag, fontsize=6.9, pad=5)
            ax.grid(axis="y", linestyle="-", alpha=0.8)
            ax.set_axisbelow(True)
            top_panels.append(save_panel(fig, tmp / f"s5_{j}.pdf"))

        fig, ax = plt.subplots(figsize=(3.55, 1.62))
        bar_cols = [BLUE_MAIN, TEAL, ORANGE]
        bar_lbls = ["REALM", "Single-class check", "Check + local scan"]
        for i, m in enumerate(["original", "guard", "scan"]):
            yv = [q.loc[(s, "main", m), "multi"] for s in ["S4", "S5"]]
            xs = np.arange(2) + (i - 1) * 0.23
            ax.bar(
                xs,
                yv,
                width=0.20,
                color=bar_cols[i],
                edgecolor="none",
                label=bar_lbls[i],
            )
            for j, v in enumerate(yv):
                ax.text(
                    xs[j],
                    v + 0.025,
                    f"{round(v * 36)}/36",
                    ha="center",
                    va="bottom",
                    fontsize=5.1,
                    color=MUTED if v == 0 else INK,
                )
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Gradient control", "Noise control"], fontsize=6.2)
        ax.set_ylim(0.0, 1.16)
        ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
        ax.set_ylabel("Fraction with $K > 1$", fontsize=6.3)
        ax.set_title(
            "Single-class false-split control (36 runs each)", fontsize=6.8, pad=5
        )
        ax.grid(axis="y", linestyle="-", alpha=0.8)
        ax.set_axisbelow(True)
        ax.legend(
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.50, -0.18),
            ncol=3,
            fontsize=4.9,
            handlelength=0.85,
            handletextpad=0.28,
            columnspacing=0.75,
        )
        p_d = save_panel(fig, tmp / "s5_d.pdf")

        fig, ax = plt.subplots(figsize=(3.55, 1.62))
        for m, col, mk, lbl, off2, off7 in [
            ("original", BLUE_MAIN, "o", "REALM", (-22, -9), (-16, -11)),
            ("scan", ORANGE, "s", "Check + local scan", (-30, 5), (-24, 5)),
        ]:
            sub = g[g.method == m].sort_values("iteration")
            sx = sub["split"].to_numpy()
            sy = sub["strict12"].to_numpy()
            ax.annotate(
                "",
                xy=(sx[1], sy[1]),
                xytext=(sx[0], sy[0]),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": col,
                    "lw": 1.45,
                    "mutation_scale": 8,
                    "shrinkA": 4,
                    "shrinkB": 4,
                },
                zorder=3,
            )
            ax.scatter(
                sx[0],
                sy[0],
                s=32,
                facecolors="white",
                edgecolors=col,
                marker=mk,
                linewidths=1.1,
                zorder=4,
            )
            ax.scatter(
                sx[1],
                sy[1],
                s=38,
                facecolors=col,
                edgecolors="white",
                marker=mk,
                linewidths=0.5,
                zorder=5,
                label=lbl,
            )
            ax.annotate(
                f"S2 ({sy[0]:.2f})",
                (sx[0], sy[0]),
                xytext=off2,
                textcoords="offset points",
                fontsize=5.1,
                color=col,
            )
            ax.annotate(
                f"S7 ({sy[1]:.2f})",
                (sx[1], sy[1]),
                xytext=off7,
                textcoords="offset points",
                fontsize=5.1,
                color=col,
                fontweight="bold",
            )
        ax.set_xlim(0.90, 1.21)
        ax.set_ylim(0.225, 0.325)
        ax.set_xlabel("Split entropy (nats, lower is less split)", fontsize=6.2)
        ax.set_ylabel("Small-domain F1", fontsize=6.3)
        ax.set_title(
            "Non-cal. F1 vs split trade-off (State 2 \u2192 State 7)",
            fontsize=6.8,
            pad=5,
        )
        ax.grid(True, linestyle="-", alpha=0.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="upper left", fontsize=5.1, handletextpad=0.25)
        p_e = save_panel(fig, tmp / "s5_e.pdf")

        h1, pos1 = layout_equal_height_row(
            top_panels, x_left=5.5, x_right=180.5, gap_col=5.5
        )
        h2, pos2 = layout_equal_height_row(
            [p_d, p_e], x_left=5.5, x_right=180.5, gap_col=6.5
        )
        m_top, m_bot, gap_row = 2.2, 2.0, 4.2
        total_h = math.ceil(m_top + h1 + gap_row + h2 + m_bot)
        y1 = total_h - m_top
        y2 = y1 - h1 - gap_row
        panels = [
            PdfPanel(
                "abc"[i],
                pos1[i][0],
                y1,
                pos1[i][1],
                top_panels[i],
                label_x=pos1[i][0] - 3.6,
                label_y=y1,
            )
            for i in range(3)
        ] + [
            PdfPanel(
                "d",
                pos2[0][0],
                y2,
                pos2[0][1],
                p_d,
                label_x=pos2[0][0] - 3.6,
                label_y=y2,
            ),
            PdfPanel(
                "e",
                pos2[1][0],
                y2,
                pos2[1][1],
                p_e,
                label_x=pos2[1][0] - 3.6,
                label_y=y2,
            ),
        ]
        assemble_pdf_figure(
            stem="figS8", page=(183.0, float(total_h)), panels=panels, out_dir=out
        )


def scaling():
    import math
    import tempfile

    sys.path.insert(0, str(base / "code" / "functions"))
    from thisplot import (
        PdfPanel,
        assemble_pdf_figure,
        layout_equal_height_row,
        measure_aspect,
    )
    from style import (
        BLUE_MAIN,
        GRAY_DARK,
        GRAY_MID,
        INK,
        METHOD_COLORS,
        MUTED,
        NAVY,
        ORANGE,
        PURPLE,
        RED,
        TEAL,
        save_panel,
        setup_arial,
    )

    setup_arial()
    ms = pd.read_table(res_root / "unified_g5/part2_merfish_seqfish_g5.tsv")
    wb_path = res_root / "unified_g5/whole_breakdown.tsv"
    w = (
        pd.read_table(wb_path)
        if wb_path.exists()
        else pd.concat([read("whole1"), read("whole2")], ignore_index=True)
    )
    x = pd.read_table(res_root / "wholeslide_scaling/realm_scaling.tsv")

    m_styles = {
        "REALM": (METHOD_COLORS["REALM"], "o", 42, "REALM (adaptive)"),
        "Initial": (METHOD_COLORS["Initial"], "D", 30, "Initial (t=0)"),
        "Fixed_v1": (METHOD_COLORS["Fixed_v1"], "^", 30, "Fixed (0.6/3.5)"),
        "PCA": (METHOD_COLORS["PCA"], "s", 30, "PCA"),
    }

    with tempfile.TemporaryDirectory(prefix="realm_figs7_") as td:
        tmp = Path(td)
        fig, axes = plt.subplots(
            1, 3, figsize=(7.25, 1.98), gridspec_kw={"wspace": 0.25}
        )
        panel_specs = [
            (
                "merfish",
                "auto_leiden",
                "MERFISH Auto Leiden (12 sec.)",
                (0.31, 0.46),
                (0.34, 0.63),
            ),
            (
                "merfish",
                "exact_leiden",
                "MERFISH Target-K Leiden (12 sec.)",
                (0.37, 0.46),
                (0.32, 0.45),
            ),
            (
                "seqfish",
                "auto_leiden",
                "seqFISH Auto Leiden (19,416 cells)",
                (0.27, 0.48),
                (0.28, 0.61),
            ),
        ]
        seen_leg = {}
        for j, (ds, prot, ttl, xlim, ylim) in enumerate(panel_specs):
            ax = axes[j]
            sub = (
                ms[(ms["cohort"] == ds) & (ms["protocol"] == prot)]
                .groupby("method")[["macro", "ari"]]
                .mean()
            )
            if "Initial" in sub.index and "REALM" in sub.index:
                ax.annotate(
                    "",
                    xy=(sub.loc["REALM", "macro"], sub.loc["REALM", "ari"]),
                    xytext=(sub.loc["Initial", "macro"], sub.loc["Initial", "ari"]),
                    arrowprops={
                        "arrowstyle": "->",
                        "color": BLUE_MAIN,
                        "lw": 1.15,
                        "shrinkA": 4.5,
                        "shrinkB": 4.5,
                    },
                    zorder=3,
                )
            for m in ["REALM", "Initial", "Fixed_v1", "PCA"]:
                if m not in sub.index:
                    continue
                row = sub.loc[m]
                col, mk, sz, lbl = m_styles[m]
                h = ax.scatter(
                    row["macro"],
                    row["ari"],
                    s=sz,
                    c=col,
                    marker=mk,
                    edgecolors="white",
                    linewidths=0.45,
                    zorder=5 if m == "REALM" else 4,
                )
                if m not in seen_leg:
                    seen_leg[m] = (h, lbl)
            if "REALM" in sub.index:
                rx, ry = sub.loc["REALM", "macro"], sub.loc["REALM", "ari"]
                if j == 1:
                    ax.annotate(
                        "REALM",
                        (rx, ry),
                        xytext=(-8, 2),
                        textcoords="offset points",
                        ha="right",
                        va="center",
                        fontsize=4.8,
                        color=BLUE_MAIN,
                        fontweight="bold",
                    )
                elif j == 0:
                    ax.annotate(
                        "REALM",
                        (rx, ry),
                        xytext=(-2, 8),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=4.8,
                        color=BLUE_MAIN,
                        fontweight="bold",
                    )
                else:
                    ax.annotate(
                        "REALM",
                        (rx, ry),
                        xytext=(-6, 8),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=4.8,
                        color=BLUE_MAIN,
                        fontweight="bold",
                    )
            if "PCA" in sub.index:
                px, py = sub.loc["PCA", "macro"], sub.loc["PCA", "ari"]
                off_p = (7, -2) if j != 1 else (-14, -10)
                ax.annotate(
                    "PCA",
                    (px, py),
                    xytext=off_p,
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=4.8,
                    color=GRAY_DARK,
                )
            ax.annotate(
                "Better",
                xy=(0.97, 0.96),
                xytext=(0.82, 0.86),
                xycoords="axes fraction",
                textcoords="axes fraction",
                ha="right",
                va="top",
                fontsize=4.65,
                color=INK,
                fontweight="bold",
                arrowprops={
                    "arrowstyle": "->",
                    "color": INK,
                    "lw": 0.85,
                    "shrinkA": 1,
                    "shrinkB": 1,
                },
            )
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_xlabel("Cell-class Macro-F1", fontsize=6.1)
            if j == 0:
                ax.set_ylabel("Cell-class ARI", fontsize=6.1)
            ax.set_title(ttl, fontsize=6.2, pad=5)
            ax.grid(True, linestyle="-", alpha=0.75)
            ax.set_axisbelow(True)
        fig.subplots_adjust(bottom=0.28)
        leg_ord = ["REALM", "Initial", "Fixed_v1", "PCA"]
        fig.legend(
            [seen_leg[m][0] for m in leg_ord],
            [seen_leg[m][1] for m in leg_ord],
            frameon=False,
            loc="lower center",
            bbox_to_anchor=(0.51, -0.02),
            ncol=4,
            fontsize=5.3,
            handletextpad=0.14,
            columnspacing=0.90,
        )
        p_a = save_panel(fig, tmp / "s7_a.pdf")

        fig, ax = plt.subplots(figsize=(3.55, 1.65))
        y_pos = np.array([1, 0])
        left = np.zeros(2)
        for name, col, c in [
            ("Load", "load_s", GRAY_DARK),
            ("Embed", "embed_s", BLUE_MAIN),
            ("Cluster", "cluster_s", ORANGE),
        ]:
            vals = w[col].to_numpy()
            ax.barh(
                y_pos,
                vals,
                left=left,
                color=c,
                height=0.44,
                edgecolor="none",
                label=name,
            )
            left = left + vals
        for yi, row in zip(y_pos, w.itertuples()):
            tot = row.load_s + row.embed_s + row.cluster_s
            ax.text(
                row.load_s + row.embed_s * 0.5,
                yi,
                f"{row.embed_s:.0f} s",
                va="center",
                ha="center",
                fontsize=5.2,
                color="white",
                fontweight="bold",
            )
            ax.text(
                row.load_s + row.embed_s + row.cluster_s * 0.5,
                yi,
                f"{row.cluster_s:.0f} s",
                va="center",
                ha="center",
                fontsize=5.2,
                color="white",
                fontweight="bold",
            )
            ax.text(
                tot + 2.5,
                yi,
                f"{tot:.1f} s",
                va="center",
                ha="left",
                fontsize=5.5,
                color=INK,
                fontweight="bold",
            )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(["Rep1\n(158k)", "Rep2\n(114k)"], fontsize=6.0)
        ax.set_ylim(-0.55, 1.85)
        ax.set_xlim(
            0,
            max(
                120.0, float((w["load_s"] + w["embed_s"] + w["cluster_s"]).max()) * 1.24
            ),
        )
        ax.set_xlabel("Shared-CPU wall time (s)", fontsize=6.4)
        ax.set_title("Whole-slide Xenium breakdown", fontsize=6.8, pad=5)
        ax.grid(axis="x", linestyle="-", alpha=0.8)
        ax.set_axisbelow(True)
        ax.legend(
            frameon=False,
            ncol=3,
            loc="upper right",
            bbox_to_anchor=(0.99, 0.99),
            fontsize=5.3,
            handlelength=0.9,
            columnspacing=0.65,
            handletextpad=0.30,
        )
        p_b = save_panel(fig, tmp / "s7_b.pdf")

        fig, ax = plt.subplots(figsize=(3.55, 1.65))
        nx = x.n_spots.to_numpy() / 1000.0
        rss = x.peak_rss_mb.to_numpy() / 1024.0
        cg = x.total_cg_iters.to_numpy()
        ax.fill_between(nx, 0, rss, color=BLUE_MAIN, alpha=0.10, linewidth=0)
        l1 = ax.plot(
            nx,
            rss,
            "-o",
            ms=3.8,
            color=BLUE_MAIN,
            lw=1.35,
            markeredgecolor="white",
            markeredgewidth=0.45,
            label="Peak RSS (GiB)",
        )
        ax.annotate(
            f"{rss[0]:.1f} GiB",
            (nx[0], rss[0]),
            xytext=(-2, 9),
            textcoords="offset points",
            ha="left",
            fontsize=5.2,
            color=NAVY,
        )
        ax.annotate(
            f"{rss[-1]:.1f} GiB",
            (nx[-1], rss[-1]),
            xytext=(-34, 4),
            textcoords="offset points",
            ha="left",
            fontsize=5.2,
            color=NAVY,
            fontweight="bold",
        )
        ax.set_xticks([5, 50, 100, 150, 200])
        ax.set_xticklabels(["5k", "50k", "100k", "150k", "200k"], fontsize=5.9)
        ax.set_ylim(0.0, max(3.6, float(rss.max()) * 1.20))
        ax.set_xlim(-5, 212)
        ax.set_xlabel("Observations (2,000 genes)", fontsize=6.4)
        ax.set_ylabel("Peak RSS (GiB)", color=BLUE_MAIN, fontsize=6.3)
        ax.tick_params(axis="y", colors=BLUE_MAIN)
        ax.grid(axis="y", linestyle="-", alpha=0.8)
        ax.set_axisbelow(True)
        ax2 = ax.twinx()
        l2 = ax2.plot(
            nx,
            cg / 1000.0,
            "--s",
            ms=3.0,
            color=TEAL,
            lw=1.1,
            markeredgecolor="white",
            markeredgewidth=0.35,
            label="Total CG iters (k)",
        )
        ax2.set_ylim(0.0, 2.4)
        ax2.set_ylabel("Total CG iters (×10³)", color=TEAL, fontsize=6.1)
        ax2.tick_params(axis="y", colors=TEAL)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(True)
        ax2.spines["right"].set_color(TEAL)
        ax2.spines["right"].set_linewidth(0.55)
        ax.set_title("Isolated memory & solver stability", fontsize=6.8, pad=5)
        lines = l1 + l2
        ax.legend(
            lines,
            [l.get_label() for l in lines],
            frameon=False,
            loc="upper left",
            fontsize=5.0,
            handlelength=1.2,
        )
        p_c = save_panel(fig, tmp / "s7_c.pdf")

        x_left, x_right = 5.5, 180.5
        w_full = x_right - x_left
        h1 = w_full * measure_aspect(p_a)
        h2, pos2 = layout_equal_height_row(
            [p_b, p_c], x_left=x_left, x_right=x_right, gap_col=6.5
        )
        m_top, m_bot, gap_row = 2.2, 2.0, 4.2
        total_h = math.ceil(m_top + h1 + gap_row + h2 + m_bot)
        y1 = total_h - m_top
        y2 = y1 - h1 - gap_row
        assemble_pdf_figure(
            stem="figS11",
            page=(183.0, float(total_h)),
            panels=[
                PdfPanel(
                    "a", x_left, y1, w_full, p_a, label_x=x_left - 3.6, label_y=y1
                ),
                PdfPanel(
                    "b",
                    pos2[0][0],
                    y2,
                    pos2[0][1],
                    p_b,
                    label_x=pos2[0][0] - 3.6,
                    label_y=y2,
                ),
                PdfPanel(
                    "c",
                    pos2[1][0],
                    y2,
                    pos2[1][1],
                    p_c,
                    label_x=pos2[1][0] - 3.6,
                    label_y=y2,
                ),
            ],
            out_dir=out,
        )


def biology():
    import math
    import tempfile

    sys.path.insert(0, str(base / "code" / "functions"))
    from thisplot import (
        PdfPanel,
        assemble_pdf_figure,
        layout_equal_height_row,
        measure_aspect,
    )
    from style import (
        BLUE_MAIN,
        GRAY_MID,
        INK,
        MUTED,
        NAVY,
        ORANGE,
        TEAL,
        save_panel,
        setup_arial,
    )

    setup_arial()
    with tempfile.TemporaryDirectory(prefix="realm_figs6_") as td:
        tmp = Path(td)
        with np.load(d / "colon_map.npz") as z:
            xy = z["xy"]
            palette = [
                "#2A8C91",
                "#D4A847",
                "#7D68A8",
                "#3B78AD",
                "#BC4D42",
                "#DF8359",
                "#D2D9DF",
            ]
            names = [
                "Connective tissue",
                "Neoplasm",
                "Non-neoplastic epi.",
                "Smooth muscle",
                "Veins",
                "Vessel",
                "Unmatched",
            ]
            assert list(z["names"]) == [
                "Connective Tissue",
                "Neoplasm",
                "Non-neoplastic Epithelium",
                "Smooth Muscle",
                "Veins",
                "Vessel",
            ]
            fig, axes = plt.subplots(
                1, 4, figsize=(7.25, 1.98), gridspec_kw={"wspace": 0.045}
            )
            for j, k in enumerate(["label", "Initial", "REALM", "PCA"]):
                ax = axes[j]
                field = z[k if j == 0 else k + "_aligned"]
                raw = z[k]
                rgb = np.ones((xy[:, 0].max() + 1, xy[:, 1].max() + 1, 3))
                rgb[xy[:, 0], xy[:, 1]] = np.array(
                    [matplotlib.colors.to_rgb(v) for v in palette]
                )[field]
                ax.imshow(rgb, interpolation="nearest")
                ax.axis("off")
                title = "Pathology" if j == 0 else k
                ax.set_title(
                    f"{title} (K = {len(np.unique(raw))})",
                    fontsize=6.4,
                    fontweight="bold" if k == "REALM" else "normal",
                    color=BLUE_MAIN if k == "REALM" else INK,
                    pad=3.5,
                )
            fig.subplots_adjust(bottom=0.14)
            handles = [
                Line2D(
                    [],
                    [],
                    marker="o",
                    mec="none",
                    ms=4.0,
                    mfc=c,
                    color=c,
                    lw=0,
                    label=n,
                )
                for c, n in zip(palette, names)
            ]
            fig.legend(
                handles=handles,
                frameon=False,
                loc="lower center",
                bbox_to_anchor=(0.50, -0.02),
                ncol=7,
                fontsize=5.1,
                handletextpad=0.16,
                columnspacing=0.55,
            )
            p_a = save_panel(fig, tmp / "s6_a.pdf")

        q = read("marker_donors")
        a = q[q.method == "REALM"].set_index("donor")
        b = q[q.method == "Initial"].set_index("donor")
        bot_panels = []
        for j, (xcol, xlab, ttl) in enumerate(
            [
                (a.coord, "Coordinate $k$-means $R^2$", "vs Coordinate $k$-means"),
                (b.r2, "Initial embedding $R^2$", "vs Initial embedding"),
            ]
        ):
            fig, ax = plt.subplots(figsize=(2.25, 1.92))
            ax.plot(
                [-0.03, 0.46], [-0.03, 0.46], color=MUTED, ls="--", lw=0.75, zorder=1
            )
            for name, yv in a.r2.items():
                col = ORANGE if name.startswith("Br") else BLUE_MAIN
                ax.scatter(
                    xcol[name], yv, c=col, s=24, lw=0.45, edgecolors="white", zorder=3
                )
            ax.set_xlim(-0.03, 0.46)
            ax.set_ylim(-0.03, 0.46)
            ax.set_xticks([0.0, 0.15, 0.30, 0.45])
            ax.set_yticks([0.0, 0.15, 0.30, 0.45])
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel(xlab, fontsize=6.3)
            if j == 0:
                ax.set_ylabel("REALM marker $R^2$", fontsize=6.3)
                leg_h = [
                    Line2D(
                        [],
                        [],
                        marker="o",
                        mec="white",
                        mew=0.4,
                        ms=4.2,
                        mfc=BLUE_MAIN,
                        lw=0,
                        label="HER2st (8)",
                    ),
                    Line2D(
                        [],
                        [],
                        marker="o",
                        mec="white",
                        mew=0.4,
                        ms=4.2,
                        mfc=ORANGE,
                        lw=0,
                        label="DLPFC (2)",
                    ),
                ]
                ax.legend(
                    handles=leg_h,
                    frameon=False,
                    loc="upper left",
                    fontsize=5.3,
                    handletextpad=0.18,
                    labelspacing=0.22,
                )
            ax.set_title(ttl, fontsize=6.8, pad=5)
            ax.grid(True, linestyle="-", alpha=0.75)
            ax.set_axisbelow(True)
            bot_panels.append(save_panel(fig, tmp / f"s6_b{j}.pdf"))

        fig, ax = plt.subplots(figsize=(2.25, 1.92))
        corn = read("crc")
        sub = auto(corn)
        stats = (
            sub.groupby(["sample", "method"])
            .macro.mean()
            .unstack()
            .dropna(subset=["Initial", "REALM"])
        )
        for _, r in stats.iterrows():
            ax.plot(
                [0, 1],
                [r.Initial, r.REALM],
                color="#B7C6D1",
                alpha=0.72,
                lw=0.65,
                zorder=1,
            )
        m_init, m_realm = float(stats["Initial"].mean()), float(stats["REALM"].mean())
        ax.plot(
            [0, 1],
            [m_init, m_realm],
            "-o",
            ms=4.2,
            lw=1.6,
            color=BLUE_MAIN,
            markeredgecolor="white",
            markeredgewidth=0.5,
            zorder=4,
        )
        ax.text(
            -0.08,
            m_init,
            f"{m_init:.2f}",
            ha="right",
            va="center",
            fontsize=5.6,
            color=NAVY,
            fontweight="bold",
        )
        ax.text(
            1.08,
            m_realm,
            f"{m_realm:.2f}",
            ha="left",
            va="center",
            fontsize=5.6,
            color=NAVY,
            fontweight="bold",
        )
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Initial", "REALM"], fontsize=6.3)
        ax.set_xlim(-0.35, 1.35)
        ax.set_ylim(0.20, 0.80)
        ax.set_yticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
        ax.set_ylabel("Tile Macro-F1", fontsize=6.3)
        ax.set_title(f"Colorectal tiles (n = {len(stats)})", fontsize=6.8, pad=5)
        ax.grid(axis="y", linestyle="-", alpha=0.8)
        ax.set_axisbelow(True)
        bot_panels.append(save_panel(fig, tmp / "s6_d.pdf"))

        x_left, x_right = 5.5, 180.5
        w_full = x_right - x_left
        h1 = w_full * measure_aspect(p_a)
        h2, pos2 = layout_equal_height_row(
            bot_panels, x_left=x_left, x_right=x_right, gap_col=6.5
        )
        m_top, m_bot, gap_row = 2.2, 2.0, 4.4
        total_h = math.ceil(m_top + h1 + gap_row + h2 + m_bot)
        y1 = total_h - m_top
        y2 = y1 - h1 - gap_row
        assemble_pdf_figure(
            stem="figS10",
            page=(183.0, float(total_h)),
            panels=[
                PdfPanel(
                    "a", x_left, y1, w_full, p_a, label_x=x_left - 3.6, label_y=y1
                ),
                PdfPanel(
                    "b",
                    pos2[0][0],
                    y2,
                    pos2[0][1],
                    bot_panels[0],
                    label_x=pos2[0][0] - 3.6,
                    label_y=y2,
                ),
                PdfPanel(
                    "c",
                    pos2[1][0],
                    y2,
                    pos2[1][1],
                    bot_panels[1],
                    label_x=pos2[1][0] - 3.6,
                    label_y=y2,
                ),
                PdfPanel(
                    "d",
                    pos2[2][0],
                    y2,
                    pos2[2][1],
                    bot_panels[2],
                    label_x=pos2[2][0] - 3.6,
                    label_y=y2,
                ),
            ],
            out_dir=out,
        )


if __name__ == "__main__":
    targets = set(sys.argv[1:])
    if not targets or "method" in targets:
        method()
    if not targets or "maps" in targets:
        maps()
    if not targets or "comparison" in targets:
        comparison()
    if not targets or "simulate" in targets:
        simulate()
    if not targets or "scaling" in targets:
        scaling()
    if not targets or "biology" in targets:
        if (d / "crc.tsv").exists():
            biology()
        else:
            print(
                f"WARNING: skipping biology() because {d / 'crc.tsv'} does not exist",
                file=sys.stderr,
            )
