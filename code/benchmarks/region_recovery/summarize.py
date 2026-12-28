from pathlib import Path
import numpy as np
import pandas as pd
from score import legacy, root

key = ["sample", "seed", "iteration"]
metrics = [
    "macro",
    "ari",
    "legacy12",
    "strict12",
    "rare5",
    "island_iou",
    "island_hit",
    "k",
    "k_true",
    "k_error",
    "split",
    "merge",
    "large_kept",
    "cut_f1",
    "false_cut",
    "missed_cut",
    "eff_e",
    "eff_s",
    "cross_e",
    "cross_s",
]
out = root / "readouts"


def write(df, name):
    df.to_csv(out / (name + ".tsv"), sep="\t", index=False, float_format="%.9g")


def best(df):
    return df.loc[df.groupby(key).sil.idxmax()].copy()


def by_donor(df, fields):
    return (
        df.groupby(fields + ["donor", "sample"])[metrics]
        .mean()
        .groupby(level=list(range(len(fields) + 1)))
        .mean()
        .reset_index()
    )


def main():
    paths = sorted((root / "scores").glob("*.tsv"))
    assert len(paths) == 105
    data = pd.concat([pd.read_csv(f, sep="\t") for f in paths], ignore_index=True)
    data["group"] = np.where(data.donor.isin(["HBRC1", "Br5292"]), "dev", "historical")
    assert not data.duplicated(key + ["resolution"]).any()
    old = data[data.resolution.isin(legacy)]
    auto = best(old)
    end = data[(data.iteration == 0) | data.final].copy()
    end["state"] = np.where(end.final, "full", "static")
    fixed = end[end.resolution.isin(legacy)]
    both = []
    for tag, rows in [
        ("auto", best(fixed)),
        ("extended", best(end[end.resolution > 0])),
        ("known", end[end.resolution < 0]),
    ]:
        both.append(rows.assign(head=tag))
    for s in ("static", "full"):
        chosen = best(fixed[fixed.state == s])[["sample", "seed", "resolution"]]
        both.append(
            fixed.merge(
                chosen, on=["sample", "seed", "resolution"], validate="many_to_one"
            ).assign(head="lock_" + s)
        )
    pair = pd.concat(both, ignore_index=True)
    assert len(pair) == 1050
    raw = pd.read_csv(
        Path(__file__).resolve().parents[3]
        / "results/benchmark_runs/spatial_all_raw.tsv",
        sep="\t",
    )
    check = pair[pair["head"].isin(["auto", "known"])].copy()
    check["method"] = check.state.map({"static": "CLARIM-Open", "full": "CLARIM"})
    check["clustering_head"] = check["head"].map(
        {"auto": "leiden_estimated_k", "known": "leiden_exact_k"}
    )
    check["slice_id"] = check["sample"]
    check = check.merge(
        raw,
        on=["seed", "slice_id", "method", "clustering_head"],
        validate="one_to_one",
        suffixes=("", "_old"),
    )
    assert len(check) == 420
    for a, b in [
        ("macro", "macro_f1"),
        ("ari", "ari_old"),
        ("legacy12", "thin_domain_mean_f1"),
        ("k", "n_pred_clusters"),
    ]:
        check["delta_" + a] = (check[a] - check[b]).abs()
    ds = [x for x in check if x.startswith("delta_")]
    check["match"] = check[ds].max(axis=1) < 1e-8
    write(
        check.groupby(["group", "state", "head"])
        .agg(
            n=("match", "size"),
            matched=("match", "sum"),
            max_f1_abs=("delta_macro", "max"),
            mean_f1_abs=("delta_macro", "mean"),
            max_k_abs=("delta_k", "max"),
        )
        .reset_index(),
        "parity",
    )
    write(
        check.loc[~check.match, ["sample", "seed", "state", "head"] + ds], "mismatches"
    )
    write(
        pair[
            ["group", "donor", "sample", "seed", "state", "head", "resolution"]
            + metrics
        ],
        "paired",
    )
    write(
        auto.groupby(["donor", "sample"])[["k_true", "n12", "n5", "n_islands"]]
        .first()
        .reset_index(),
        "support",
    )
    dn = by_donor(pair, ["group", "head", "state"])
    write(dn, "donor")
    write(
        dn.groupby(["group", "head", "state"])[metrics].mean().reset_index(),
        "comparison",
    )
    hist = dn[dn.group == "historical"]
    rows = []
    for head, d in hist.groupby("head"):
        diff = (
            d[d.state == "full"].set_index("donor")[metrics]
            - d[d.state == "static"].set_index("donor")[metrics]
        )
        for met in metrics:
            values = diff[met].dropna().values
            if len(values):
                boot = (
                    np.random.default_rng(20261212)
                    .choice(values, size=(10000, len(values)), replace=True)
                    .mean(axis=1)
                )
                rows.append(
                    dict(
                        head=head,
                        metric=met,
                        n=len(values),
                        positive=int((values > 1e-10).sum()),
                        negative=int((values < -1e-10).sum()),
                        delta=values.mean(),
                        median=np.median(values),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                    )
                )
    write(pd.DataFrame(rows), "changes")
    curves = by_donor(auto, ["group", "iteration"])
    write(curves, "trajectory_by_donor")
    write(
        curves.groupby(["group", "iteration"])[metrics].mean().reset_index(),
        "trajectory",
    )
    write(
        by_donor(end[end.resolution > 0], ["group", "resolution", "state"])
        .groupby(["group", "resolution", "state"])[metrics]
        .mean()
        .reset_index(),
        "sweep",
    )
    print("endpoint matches", check.match.sum(), "of", len(check))
    print("round count", auto.groupby(["sample", "seed"]).size().value_counts())
    print(hist.groupby(["head", "state"])[metrics[:11]].mean().to_string())


if __name__ == "__main__":
    main()
