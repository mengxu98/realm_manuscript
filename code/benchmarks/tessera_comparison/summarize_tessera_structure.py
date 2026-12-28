"""Compute exact matched-split (0.05 nat) and matched-false-cut (0.02) paired donor
bootstrap contrasts (20,000 resamples, seed 7141) for REALM vs Tessera, mirroring
code/benchmarks/structure/summarize.py identically.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[3] / "results"
KEYS = ["sample", "donor", "seed"]
MEASURES = "k macro ari strict12 rare5 island_iou split merge large_kept false_cut missed_cut cut_f1".split()
GRID = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2]


def choose(a):
    scores = a[a.resolution.isin(GRID)]
    return scores.loc[scores["sil"].idxmax()]


def match(a, b, limit):
    if limit == "count":
        x = a.loc[a.groupby("k").sil.idxmax()]
        y = b.loc[b.groupby("k").sil.idxmax()]
        shared = np.intersect1d(x.k, y.k)
        return x[x.k.isin(shared)].sort_values("k"), y[y.k.isin(shared)].sort_values(
            "k"
        )
    metric = "split"
    if isinstance(limit, str):
        metric = "false_cut"
        limit = float(limit[3:])
    cost = abs(a[metric].values[:, None] - b[metric].values[None, :])
    i, j = linear_sum_assignment(np.where(cost <= limit, cost, 100.0))
    ok = cost[i, j] <= limit
    return a.iloc[i[ok]], b.iloc[j[ok]]


def main():
    scan_realm = pd.read_table(ROOT / "structure/scan.tsv")
    scan_realm = scan_realm[scan_realm.method == "REALM"].copy()
    scan_tess = pd.read_table(ROOT / "tessera_comparison/tessera_structure_scan.tsv")
    assert len(scan_realm) == 960 and len(scan_tess) == 960
    raw = pd.concat([scan_realm, scan_tess], ignore_index=True)

    pairs = []
    for key, block in raw.groupby(KEYS):
        methods = {k: v for k, v in block.groupby("method")}
        final = methods["REALM"]
        b = methods["Tessera"]
        for rule in (
            "count",
            0.025,
            0.05,
            0.10,
            "cut0.01",
            "cut0.02",
            "cut0.04",
            "auto",
        ):
            if rule == "auto":
                x, y = final.loc[[choose(final).name]], b.loc[[choose(b).name]]
            else:
                x, y = match(final, b, rule)
            for i, j in zip(x.index, y.index):
                pairs.append((*key, str(rule), "Tessera", i, j))

    pairs = pd.DataFrame(pairs, columns=KEYS + ["rule", "other", "i", "j"])
    for label, col in [("left", "i"), ("right", "j")]:
        assert raw.loc[pairs[col], KEYS].reset_index(drop=True).equals(pairs[KEYS])
        src = raw.loc[pairs[col], ["resolution"] + MEASURES].reset_index(drop=True)
        pairs[label + "_res"] = src.resolution
        pairs[[label + "_" + m for m in MEASURES]] = src[MEASURES]
    pairs = pairs.drop(columns=["i", "j"])

    cols = [s + "_" + m for s in ("left", "right") for m in MEASURES]
    tags = ["rule", "other"]
    seed_df = pairs.groupby(tags + KEYS)[cols].mean().reset_index()
    donors = (
        seed_df.groupby(tags + ["donor", "sample"])[cols]
        .mean()
        .groupby(level=[0, 1, 2])
        .mean()
        .reset_index()
    )

    rows = []
    for (rule, name), g in donors.groupby(tags):
        block = seed_df[(seed_df.rule == rule) & (seed_df.other == name)]
        used = pairs[(pairs.rule == rule) & (pairs.other == name)]
        for m in MEASURES:
            left, right = "left_" + m, "right_" + m
            values = g[[left, right]].dropna()
            delta = (values[left] - values[right]).to_numpy()
            n = len(delta)
            if not n:
                continue
            rng = np.random.default_rng(7141)
            boot = rng.choice(delta, (20000, n)).mean(axis=1)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            rows.append(
                dict(
                    rule=rule,
                    other=name,
                    metric=m,
                    pairs=len(used),
                    runs=len(block),
                    eligible_runs=int(block[left].notna().sum()),
                    donors=n,
                    left=values[left].mean(),
                    right=values[right].mean(),
                    change=delta.mean(),
                    median=np.median(delta),
                    up=int((delta > 1e-9).sum()),
                    down=int((delta < -1e-9).sum()),
                    lo=lo,
                    hi=hi,
                    mean_gap=abs(used.left_split - used.right_split).mean(),
                    mean_cut_gap=abs(used.left_false_cut - used.right_false_cut).mean(),
                )
            )

    summary = pd.DataFrame(rows)
    out = ROOT / "tessera_comparison/tessera_structure_summary.tsv"
    summary.to_csv(out, sep="\t", index=False, float_format="%.10g")
    print("Saved:", out)
    print(
        summary[
            (summary.rule.isin(["0.05", "cut0.02", "count"]))
            & (
                summary.metric.isin(
                    [
                        "island_iou",
                        "strict12",
                        "macro",
                        "cut_f1",
                        "false_cut",
                        "missed_cut",
                    ]
                )
            )
        ][
            [
                "rule",
                "metric",
                "pairs",
                "runs",
                "donors",
                "left",
                "right",
                "change",
                "lo",
                "hi",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
