from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[3] / "results"
d = root / "balance"
keys = ["sample", "donor", "seed"]
scores = "macro ari strict12 island_iou split merge false_cut missed_cut cut_f1 large_kept k".split()
ext_scores = (
    "marker image coord_marker coord_image gain_marker gain_image k cut".split()
)
variants = ["Mean", "Adaptive", "Context"]


def write(df, name):
    df.to_csv(d / (name + ".tsv"), index=False, sep="\t", float_format="%.10g")


def means(df, by, cols):
    return (
        df.groupby(by + ["sample"])[cols]
        .mean()
        .groupby(level=list(range(len(by))))
        .mean()
        .reset_index()
    )


def paired(a, b, by, cols):
    data = a.merge(b, on=by, validate="1:1", suffixes=("_new", "_base"))
    result = data[by].copy()
    for m in cols:
        result[m] = data[m + "_new"] - data[m + "_base"]
    return result


def contrasts(df, cols):
    rows = []
    for (cohort, head, method), g in df.groupby(["cohort", "head", "method"]):
        for m in cols:
            delta = g[m].dropna().values
            if not len(delta):
                continue
            lo, hi = np.quantile(
                np.random.default_rng(4142).choice(delta, (20000, len(delta))).mean(1),
                [0.025, 0.975],
            )
            rows.append(
                dict(
                    cohort=cohort,
                    head=head,
                    method=method,
                    metric=m,
                    n=len(delta),
                    change=delta.mean(),
                    lo=lo,
                    hi=hi,
                    up=(delta > 1e-9).sum(),
                    down=(delta < -1e-9).sum(),
                )
            )
    return pd.DataFrame(rows)


def history():
    df = pd.read_table(d / "history.tsv")
    assert len(df) == 6300 and not df.duplicated(keys + ["method", "resolution"]).any()
    assert df.groupby(keys + ["method"]).size().eq(12).all() and set(df.seed) == {
        11,
        19,
        29,
        41,
        53,
    }
    df["cohort"] = np.where(
        df.donor.isin(["Br5292", "HBRC1"]), "development", "history"
    )
    best = df[df.resolution.isin([0.2, 0.4, 0.6, 0.8, 1.0, 1.2])]
    best = best.loc[best.groupby(keys + ["method"]).sil.idxmax()].copy()
    old = pd.read_table(root / "final_validation/endpoints.tsv").query(
        "head=='leiden_estimated_k'"
    )
    check = best.merge(old, on=keys + ["method"], suffixes=("", "_old"), validate="1:1")
    assert len(check) == 210
    for m in scores:
        np.testing.assert_allclose(check[m], check[m + "_old"], atol=1e-8, err_msg=m)
    cols = scores + ["auto_stability"]
    donor = means(best, ["cohort", "method", "donor"], cols)
    write(donor, "history_donors")
    write(
        donor.groupby(["cohort", "method"])[cols].mean().reset_index(),
        "history_summary",
    )
    seedmeans = (
        best.groupby(["cohort", "method", "seed", "donor"])[cols]
        .mean()
        .groupby(level=[0, 1, 2])
        .mean()
        .reset_index()
    )
    write(seedmeans, "by_seed")
    grid = df.loc[df.groupby(keys + ["method", "k"]).sil.idxmax()]
    runs = []
    for name in ["Initial"] + variants:
        for head, tab, extra in [("auto", best, []), ("shared", grid, ["k"])]:
            by = ["cohort"] + keys + extra
            delta = paired(
                tab[tab.method == name],
                tab[tab.method == "REALM"],
                by,
                [m for m in scores if m not in extra],
            )
            if extra:
                delta["k"] = 0.0
            avg = delta.groupby(["cohort"] + keys)[scores].mean().reset_index()
            runs.append(avg.assign(method=name, head=head))
    run = pd.concat(runs, ignore_index=True)
    write(run, "paired_runs")
    diff = means(run, ["cohort", "head", "method", "donor"], scores)
    write(diff, "history_changes")
    con = contrasts(diff, scores)
    write(con, "history_intervals")
    change = con.query("cohort=='history' and head=='auto'").pivot(
        index="method", columns="metric", values="change"
    )
    quality = change.loc[variants, ["macro", "ari", "strict12", "island_iou"]]
    passed = (
        (quality.max(1) >= 0.01)
        & (quality.min(1) >= -0.02)
        & (change.loc[variants, ["split", "merge"]].max(1) <= 0.05)
    )
    print("Archived automatic scores reproduced:", len(check))
    print(change[scores].round(4).to_string())
    print("Historical trade-off", passed.to_dict())


def external():
    a = pd.read_table(d / "external.tsv")
    samples = pd.read_table(d / "prepare.tsv")
    assert (
        len(a) == 1080
        and len(samples) == 12
        and a.groupby(["head", "method", "sample"]).seed.nunique().eq(5).all()
    )
    assert samples.groupby("donor").size().eq(3).all() and set(a.seed) == {
        11,
        19,
        29,
        41,
        53,
    }
    assert not a.duplicated(keys + ["method", "head"]).any()
    tmp = a.merge(samples, on=["sample", "donor"], validate="m:1")
    assert len(tmp) == len(a) and (tmp.kept == tmp.spots).all()
    assert (
        a.groupby(keys + ["k"])[["coord_marker", "coord_image"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    )
    common = a.query("head=='common'").groupby(keys).k
    assert common.nunique().eq(1).all()
    pd.testing.assert_series_equal(
        common.first(),
        a.query("head=='auto' and method=='REALM'").set_index(keys).k.sort_index(),
    )
    for m in ["marker", "image"]:
        a["gain_" + m] = a[m] - a["coord_" + m]
    donor = means(a, ["head", "method", "donor"], ext_scores)
    write(donor, "external_donors")
    ext = donor.groupby(["head", "method"])[ext_scores].mean().reset_index()
    write(ext, "external_summary")
    rows = []
    for name, g in donor.groupby("method"):
        rows.append(
            paired(
                g, donor[donor.method == "REALM"], ["head", "donor"], ext_scores
            ).assign(method=name, cohort="SCC")
        )
    diff = pd.concat(rows, ignore_index=True)
    write(diff, "external_changes")
    con = contrasts(diff, ext_scores)
    write(con, "external_intervals")
    print(
        "Selected, matched and retained",
        samples[["selected", "matched", "kept"]].sum().to_dict(),
    )
    print(ext.round(4).to_string(index=False))
    t = diff.query("head=='auto' and method in @variants").groupby("method")
    print(
        "External trade-off",
        (
            (t.marker.mean() > 0)
            & (t.marker.apply(lambda x: (x > 0).sum()) >= 3)
            & (t.image.mean() >= -0.01)
        ).to_dict(),
    )


if __name__ == "__main__":
    history()
    external()
