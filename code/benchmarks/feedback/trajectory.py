from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[3] / "results"
out = root / "feedback"
regional = root / "region_recovery/primary"
runs = ["donor", "sample", "seed"]
by = ["group", "donor", "iteration"]
metrics = "cross_e cross_s eff_e eff_s macro ari strict12 island_iou k split merge false_cut missed_cut cut_f1".split()


def summarize(t, profiles):
    t = t.sort_values(runs + ["iteration"]).copy()
    assert len(t) == 840 and not t.duplicated(runs + ["iteration"]).any()
    assert set(t.iteration) == set(range(8)) and t.groupby(runs).size().eq(8).all()
    assert (
        t.groupby("sample").seed.nunique().eq(5).all() and t["sample"].nunique() == 21
    )
    assert t.groupby(runs).n_components.nunique().eq(1).all()
    assert t.max_cg_rel_residual.between(0, 1e-6, inclusive="right").all()
    t["energy_fraction"] = t.energy / t.groupby(runs).energy.transform("first")
    assert t.loc[t.iteration == 7, "energy_fraction"].lt(1).all()
    assert t.groupby(runs).energy.diff().dropna().le(1e-8).all()
    t.loc[t.iteration == 0, "subspace_delta"] = np.nan
    t["group"] = np.where(t.donor.isin(["HBRC1", "Br5292"]), "dev", "historical")
    assert t.query("group=='historical'").donor.nunique() == 10
    cols = ["energy_fraction", "subspace_delta"]
    drift = (
        t.groupby(by + ["sample"])[cols]
        .mean()
        .groupby(level=[0, 1, 2])
        .mean()
        .reset_index()
    )
    donors = drift.merge(
        profiles[by + metrics], how="outer", on=by, indicator=True, validate="1:1"
    )
    assert len(donors) == 96 and donors._merge.eq("both").all()
    donors = donors.drop(columns="_merge")
    means = donors.groupby(["group", "iteration"])[cols + metrics].mean().reset_index()
    ref = pd.read_table(regional / "trajectory.tsv").sort_values(["group", "iteration"])
    np.testing.assert_allclose(means[metrics], ref[metrics], atol=2e-8)
    paired = pd.read_table(regional / "paired.tsv").query("head=='auto'").copy()
    paired["iteration"] = paired.state.map({"static": 0, "full": 7})
    assert len(paired) == 210 and not paired.duplicated(runs + ["iteration"]).any()
    ends = (
        paired.groupby(by + ["sample"])[metrics].mean().groupby(level=[0, 1, 2]).mean()
    )
    np.testing.assert_allclose(
        donors.set_index(by).loc[ends.index, metrics], ends, atol=2e-8
    )
    rows = []
    for group, g in donors.groupby("group"):
        start = g[g.iteration == 0].set_index("donor")
        for i in range(1, 8):
            last = g[g.iteration == i].set_index("donor")
            for m in ["energy_fraction"] + metrics:
                diff = (last[m] - start[m]).dropna().values
                if len(diff) == 0:
                    continue
                boot = (
                    np.random.default_rng(8317)
                    .choice(diff, (20000, len(diff)))
                    .mean(axis=1)
                )
                lo, hi = np.quantile(boot, [0.025, 0.975])
                rows.append(
                    dict(
                        group=group,
                        iteration=i,
                        metric=m,
                        n=len(diff),
                        change=diff.mean(),
                        lo=lo,
                        hi=hi,
                        up=(diff > 1e-9).sum(),
                        down=(diff < -1e-9).sum(),
                    )
                )
    return donors, means, pd.DataFrame(rows)


if __name__ == "__main__":
    data = pd.read_table(root / "final_validation/trajectories.tsv").rename(
        columns={"iter": "iteration"}
    )
    result = summarize(data, pd.read_table(regional / "trajectory_by_donor.tsv"))
    out.mkdir(exist_ok=True)
    for a, name in zip(result, ["donors", "states", "changes"]):
        a.to_csv(out / (name + ".tsv"), sep="\t", index=False, float_format="%.10g")
    print(result[1].query("group=='historical'").round(5).to_string(index=False))
    print(
        result[2]
        .query("group=='historical' and iteration==7")
        .round(5)
        .to_string(index=False)
    )
