from pathlib import Path
import numpy as np
import pandas as pd
from diagnostics import read, canvas, save, blue, teal, red, gray

sizes = [6, 12, 25, 50, 125, 250]
variants = ["static", "full", "local"]
labels = ["Static", "REALM", "Local scan"]
colors = [gray, blue, teal]
markers = ["s", "o", "D"]
root = Path(__file__).resolve().parents[3] / "results/region_recovery"


def contrasts(df):
    rng = np.random.default_rng(20261212)
    rows = []
    for (scenario, target), part in df.groupby(["scenario", "target"]):
        for metric in [
            "k_error",
            "macro",
            "ari",
            "strict12",
            "island_iou",
            "island_hit",
            "split",
            "merge",
            "false_cut",
            "multi",
        ]:
            dfm = part.pivot(
                index=["level", "condition", "replicate"],
                columns="variant",
                values=metric,
            )
            for start, end in [
                ("static", "full"),
                ("full", "null_check"),
                ("full", "local"),
            ]:
                dif = (dfm[end] - dfm[start]).dropna()
                if dif.empty:
                    continue
                v = dif.to_numpy().reshape(-1, 10)
                sampled = rng.integers(10, size=(2500, len(v), 10))
                dist = v[np.arange(len(v))[None, :, None], sampled].mean(axis=(1, 2))
                rows.append(
                    [
                        scenario,
                        target,
                        metric,
                        start,
                        end,
                        len(dif),
                        dif.mean(),
                        *np.quantile(dist, [0.025, 0.975]),
                    ]
                )
    pd.DataFrame(
        rows,
        columns=[
            "scenario",
            "target",
            "metric",
            "start",
            "end",
            "n",
            "mean_delta",
            "lo",
            "hi",
        ],
    ).to_csv(root / "screen_contrasts.tsv", sep="\t", index=False, float_format="%.9g")


def plot(df):
    fig, (a, b, c, d) = canvas(
        [
            "Embedded island",
            "Weak subregion within a larger domain",
            "False splits in single-domain simulations",
            "Effect on real development sections",
        ]
    )
    for ax, scenario, target in [(a, "S1", "main"), (b, "S6", "fine")]:
        sub = df[(df.scenario == scenario) & (df.target == target)]
        tab = sub.groupby(["variant", "level"]).strict12.mean()
        for v, label, color, marker in zip(variants, labels, colors, markers):
            ax.plot(
                range(6),
                tab.loc[v].values,
                color=color,
                marker=marker,
                label=label,
                lw=1.25,
            )
        ax.set_xticks(range(6), sizes)
        ax.set_xlabel("Spots in the target region (of 2,500)")
        ax.set_ylabel("Target-class F1")
        ax.set_ylim(-0.05, 1.26)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.legend(
            loc="upper left",
            ncol=3,
            handlelength=1.35,
            columnspacing=1.15,
            handletextpad=0.5,
        )
    null = (
        df[df.scenario.isin(["S4", "S5"])].groupby(["scenario", "variant"]).multi.mean()
    )
    for i, v in enumerate(variants):
        bars = c.bar(
            np.arange(2) + (i - 1) * 0.24,
            [100 * null[s, v] for s in ["S4", "S5"]],
            color=colors[i],
            width=0.22,
            label=labels[i],
        )
        c.bar_label(bars, fmt="%.1f", fontsize=7, padding=2)
    c.set_xticks([0, 1], ["Gradient", "Scattered noise"])
    c.set_ylim(0, 130)
    c.set_yticks([0, 25, 50, 75, 100])
    c.set_ylabel("Simulations with >1 cluster (%)")
    c.legend(
        loc="upper center",
        ncol=3,
        handlelength=1.15,
        columnspacing=1.2,
        handletextpad=0.45,
    )
    dev = read("local_means").query("iteration==7 and policy!='null_check'")
    for i, donor in enumerate(["HBRC1", "Br5292"]):
        part = dev[dev.donor == donor].set_index("policy").loc[["original", "local"]]
        x = part.split.values
        y = part.rare5.values
        d.annotate(
            "",
            xy=(x[1], y[1]),
            xytext=(x[0], y[0]),
            arrowprops=dict(arrowstyle="->", color=gray, lw=1.1, shrinkA=3, shrinkB=3),
        )
        for j in range(2):
            d.plot(
                x[j],
                y[j],
                marker=markers[j + 1],
                color=colors[j + 1],
                linestyle="none",
                label=labels[j + 1] if not i else None,
            )
        d.text(x[0] + 0.025, y[0] - 0.019, donor, fontsize=7.5)
    d.set_xlabel("Split entropy (nats)")
    d.set_ylabel("Rare-class F1")
    d.set_xlim(0.53, 1.69)
    d.set_ylim(0.37, 0.71)
    d.legend(loc="upper left", handletextpad=0.25)
    save(fig, "screen")


if __name__ == "__main__":
    df = read("screen")
    assert df.seed.nunique() == 720 and len(df) == 3360
    assert not df.duplicated(["seed", "target", "variant"]).any()
    assert (
        df.groupby(["scenario", "level", "condition", "target", "variant"]).size() == 10
    ).all()
    assert (df.query("scenario in ['S4','S5']").k_true == 1).all()
    assert (df.multi == (df.k > 1).astype(int)).all()
    contrasts(df)
    plot(df)
