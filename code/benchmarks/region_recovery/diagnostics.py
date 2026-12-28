from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import font_manager as fm, pyplot as plt

for style in ["regular", "bold"]:
    font = fm.findfont(
        fm.FontProperties(family="Arial", weight=style), fallback_to_default=False
    )
    assert fm.FontProperties(fname=font).get_name() == "Arial"
repo = Path(__file__).resolve().parents[3]
data = repo / "results/region_recovery"
out = repo / "figures/region_recovery"
out.mkdir(parents=True, exist_ok=True)
blue, teal, red, ink, gray = "#2177B8", "#007E70", "#C1502D", "#1B3044", "#68798B"
mpl.rcParams.update(
    {
        "font.family": "Arial",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.55,
        "axes.edgecolor": gray,
        "xtick.color": ink,
        "ytick.color": ink,
        "text.color": ink,
        "axes.labelcolor": ink,
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.titleweight": "bold",
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "legend.frameon": False,
        "legend.fontsize": 7,
        "lines.linewidth": 1.45,
        "lines.markersize": 4,
    }
)


def read(name):
    return pd.read_table(data / (name + ".tsv"))


def canvas(titles):
    fig, axes = plt.subplots(2, 2, figsize=(7.35, 5.05))
    fig.subplots_adjust(
        left=0.11, right=0.965, top=0.90, bottom=0.105, hspace=0.64, wspace=0.48
    )
    for i, (ax, title) in enumerate(zip(axes.flat, titles)):
        ax.set_title(title, loc="left", pad=10)
        ax.text(
            -0.235, 1.078, "ABCD"[i], transform=ax.transAxes, fontsize=11, weight="bold"
        )
        ax.set_axisbelow(True)
        ax.grid(axis="y", linewidth=0.5, color="#E4EBF0")
    return fig, axes.flat


def save(fig, stem):
    for ext in ["pdf", "png"]:
        fig.savefig(out / f"{stem}.{ext}", dpi=320, facecolor="white")
    plt.close(fig)


def plot_trajectories():
    t = read("primary/trajectory").query("group=='historical'")
    d = (
        read("donor_influence")
        .query("start==0 and metric=='island_iou'")
        .sort_values("individual_delta")
    )
    fig, (a, b, c, e) = canvas(
        [
            "Small-region recovery",
            "Splitting and merging",
            "Change in island IoU by donor",
            "Effect of clustering at rounds 0 and 7",
        ]
    )
    for ax in (a, b):
        ax.set_xticks(range(8))
        ax.set_xlim(-0.3, 7.3)
        ax.set_xlabel("Iteration")
    a.plot(t.iteration, t.island_iou, "o-", color=teal, label="Island IoU")
    a.plot(t.iteration, t.strict12, "s-", color=blue, label="Small-class F1")
    a.set_ylim(0.13, 0.465)
    a.set_ylabel("Mean score")
    a.legend(loc="upper left", ncol=2, columnspacing=1.2)
    b.plot(t.iteration, t.split, "o-", color=red, label="Split")
    b.plot(t.iteration, t["merge"], "s-", color=blue, label="Merge")
    b.set_ylim(0.55, 1.225)
    b.set_ylabel("Conditional entropy (nats)")
    b.legend(loc="upper left", ncol=2)
    for ax in (c, e):
        ax.grid(False)
        ax.grid(axis="x", linewidth=0.5, color="#E4EBF0")
        ax.axvline(0, color=gray, lw=0.7)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    y = np.arange(len(d))
    c.set_yticks(y, d.excluded.str.replace("_", " "))
    c.hlines(y, 0, d.individual_delta, color=gray, linewidth=0.75)
    c.scatter(
        d.individual_delta,
        y,
        c=[teal if v > 0 else red for v in d.individual_delta],
        s=17,
        zorder=3,
    )
    c.set_xlim(-0.045, 0.56)
    c.set_ylim(-0.6, 8.6)
    c.set_xlabel("Island IoU difference (round 7 − round 0)")
    q = read("primary/comparison").query("group=='historical'")
    m = read("matched_means").query("group=='historical'")
    names = ["Auto Leiden", "Shared K", "Exact Leiden", "K-means", "GMM", "Ward"]
    tags = ["auto", "shared_k", "known", "kmeans", "gmm_diag", "ward"]
    x = []
    for tag in tags:
        if tag in ("auto", "known"):
            part = q[q["head"] == tag].set_index("state").loc[["static", "full"]]
        else:
            part = m[m["head"] == tag].sort_values("iteration")
        x.append(part.island_iou.to_numpy())
    x = np.array(x)
    y = np.arange(len(x))[::-1]
    e.set_yticks(y, names)
    e.hlines(y, x.min(1), x.max(1), color=gray, linewidth=1)
    e.scatter(
        x[:, 0],
        y,
        color="white",
        edgecolor=blue,
        linewidth=1,
        s=24,
        label="Static",
        zorder=3,
    )
    e.scatter(x[:, 1], y, color=teal, marker="D", s=12, label="REALM", zorder=4)
    e.set_xlim(0.23, 0.415)
    e.set_xticks([0.24, 0.28, 0.32, 0.36, 0.40])
    e.set_ylim(-0.6, 6.8)
    e.legend(loc="upper left", ncol=2, handletextpad=0.3, columnspacing=1.5)
    e.set_xlabel("Mean island IoU")
    save(fig, "trajectory")


if __name__ == "__main__":
    plot_trajectories()
