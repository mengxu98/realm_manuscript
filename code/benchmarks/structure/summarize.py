from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

root = Path(__file__).resolve().parents[3] / "results"
d = root / "structure"
keys = ["sample", "donor", "seed"]
measures = "k macro ari strict12 rare5 island_iou split merge large_kept false_cut missed_cut cut_f1".split()
grid = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2]


def choose(a, kind):
    scores = a[a.resolution.isin(grid)]
    return scores.loc[scores[kind].idxmax()]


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


def validate(raw):
    assert (
        len(raw) == 10560 and not raw.duplicated(keys + ["method", "resolution"]).any()
    )
    assert raw.groupby(keys + ["method"]).size().eq(12).all()
    best = raw[raw.resolution.isin(grid)]
    best = best.loc[best.groupby(keys + ["method"]).sil.idxmax()]
    old = pd.concat(
        [
            pd.read_table(root / "final_validation" / (name + ".tsv"))
            for name in ("references", "endpoints", "ablations")
        ],
        ignore_index=True,
    )
    old = old[old["head"].fillna("leiden_estimated_k") == "leiden_estimated_k"]
    merged = best.merge(
        old, on=keys + ["method"], suffixes=("", "_base"), validate="1:1"
    )
    assert len(merged) == 880
    for m in measures:
        np.testing.assert_allclose(merged[m], merged[m + "_base"], atol=1e-8, err_msg=m)


def collect(raw):
    pairs = []
    for key, block in raw.groupby(keys):
        methods = {k: v for k, v in block.groupby("method")}
        final = methods.pop("REALM")
        primary = final
        twin = methods.pop("full")
        for name, b in methods.items():
            final = twin if name in ablations else primary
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
                    x, y = (
                        final.loc[[choose(final, "sil").name]],
                        b.loc[[choose(b, "sil").name]],
                    )
                else:
                    x, y = match(final, b, rule)
                for i, j in zip(x.index, y.index):
                    pairs.append((*key, rule, name, i, j))
        pairs.append(
            (
                *key,
                "path",
                "REALM",
                choose(primary, "path_sil").name,
                choose(primary, "sil").name,
            )
        )
    pairs = pd.DataFrame(pairs, columns=keys + ["rule", "other", "i", "j"])
    pairs["rule"] = pairs.rule.astype(str)
    for label, col in [("left", "i"), ("right", "j")]:
        assert raw.loc[pairs[col], keys].reset_index(drop=True).equals(pairs[keys])
        source = raw.loc[pairs[col], ["resolution"] + measures].reset_index(drop=True)
        pairs[label + "_res"] = source.resolution
        pairs[[label + "_" + m for m in measures]] = source[measures]
    assert (pairs.query("rule=='count'").eval("left_k==right_k")).all()
    for rule in ["0.025", "0.05", "0.1", "cut0.01", "cut0.02", "cut0.04"]:
        m = "false_cut" if rule.startswith("cut") else "split"
        g = pairs[pairs.rule == rule]
        assert (
            abs(g["left_" + m] - g["right_" + m]) <= float(rule.replace("cut", ""))
        ).all()
        for side in ["left", "right"]:
            assert not g.duplicated(keys + ["other", side + "_res"]).any()
    return pairs.drop(columns=["i", "j"])


def summarize(pairs):
    cols = [s + "_" + m for s in ("left", "right") for m in measures]
    tags = ["rule", "other"]
    seed = pairs.groupby(tags + keys)[cols].mean().reset_index()
    donors = (
        seed.groupby(tags + ["donor", "sample"])[cols]
        .mean()
        .groupby(level=[0, 1, 2])
        .mean()
        .reset_index()
    )
    org = pd.read_table(root / "region_recovery/matched_donors.tsv").query(
        "group=='historical' and head=='shared_k'"
    )
    for it, side in [(0, "right"), (7, "left")]:
        ref = org[org.iteration == it].set_index("donor").sort_index()
        obs = (
            donors.query("rule=='count' and other=='Initial'")
            .set_index("donor")
            .sort_index()
        )
        for m in measures:
            if m in ref:
                np.testing.assert_allclose(obs[side + "_" + m], ref[m], atol=1e-8)
    rows = []
    for (rule, name), g in donors.groupby(tags):
        block = seed[(seed.rule == rule) & (seed.other == name)]
        used = pairs[(pairs.rule == rule) & (pairs.other == name)]
        for m in measures:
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
                    eligible_runs=block[left].notna().sum(),
                    donors=n,
                    left=values[left].mean(),
                    right=values[right].mean(),
                    change=delta.mean(),
                    median=np.median(delta),
                    up=(delta > 1e-9).sum(),
                    down=(delta < -1e-9).sum(),
                    lo=lo,
                    hi=hi,
                    mean_gap=abs(used.left_split - used.right_split).mean(),
                    mean_cut_gap=abs(used.left_false_cut - used.right_false_cut).mean(),
                )
            )
    return donors, pd.DataFrame(rows)


ablations = ["no_affine", "no_edges", "no_basis", "fixedrank", "uncoupled"]

if __name__ == "__main__":
    scan = pd.read_table(d / "scan.tsv")
    paired = pd.read_table(d / "paired.tsv")
    assert set(paired.method) == set(ablations + ["full"]) and len(paired) == 5760
    assert not paired.duplicated(keys + ["method", "resolution"]).any()
    raw = pd.concat([scan[~scan.method.isin(ablations)], paired], ignore_index=True)
    validate(raw[raw.method != "full"])
    assert raw.groupby(keys).method.nunique().eq(12).all()
    assert raw.groupby(keys + ["method"]).size().eq(12).all()
    assert raw.path_sil.count() == 480
    pairs = collect(raw)
    donors, summary = summarize(pairs)
    for tab, name in [(pairs, "pairs"), (donors, "donors"), (summary, "summary")]:
        tab.to_csv(d / (name + ".tsv"), index=False, sep="\t", float_format="%.10g")
    check = summary.query("rule=='path'").set_index("metric").change
    print("Trajectory selection", check.round(4).to_dict())
    print(
        "Joint criteria",
        check.split < 0
        and check.strict12 >= -0.01
        and check.island_iou >= -0.01
        and check["merge"] <= 0.01
        and check.ari >= -0.01,
    )
