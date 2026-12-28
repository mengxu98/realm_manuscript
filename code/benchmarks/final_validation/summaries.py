from pathlib import Path
import itertools
import numpy as np
import pandas as pd

base = Path(__file__).resolve().parents[3]
data = base / "results"
d = data / "final_validation"


def put(df, name):
    df.to_csv(d / (name + ".tsv"), sep="\t", index=False, float_format="%.10g")


def get(name):
    return pd.read_table(d / (name + ".tsv"))


def donors(frame, by, metrics):
    return (
        frame.groupby(by + ["donor", "sample"], as_index=False)[metrics]
        .mean()
        .groupby(by + ["donor"], as_index=False)[metrics]
        .mean()
    )


def boot(s):
    x = np.array(s.dropna())
    if len(x) == 0:
        return dict(n=0)
    rng = np.random.default_rng(7122026)
    dist = x[rng.integers(0, len(x), (20000, len(x)))].mean(1)
    signs = np.array(list(itertools.product([-1, 1], repeat=len(x))))
    return dict(
        n=len(x),
        positive=(x > 0).sum(),
        negative=(x < 0).sum(),
        mean=x.mean(),
        median=np.median(x),
        lo=np.quantile(dist, 0.025),
        hi=np.quantile(dist, 0.975),
        p=np.mean(np.abs(signs @ x) >= abs(x.sum()) - 1e-10),
        loo_min=min((x.sum() - x) / (len(x) - 1)),
        loo_max=max((x.sum() - x) / (len(x) - 1)),
    )


def adjust(x):
    i = np.argsort(x)
    return np.maximum.accumulate(np.asarray(x)[i] * np.arange(len(x), 0, -1)).clip(
        0, 1
    )[np.argsort(i)]


def main():
    raw = pd.read_table(data / "benchmark_runs/spatial_all_raw.tsv")
    key = ["method", "slice_id", "seed"]
    for col in [
        "energy_monotone",
        "cg_converged",
        "max_cg_rel_residual",
        "n_components_init",
        "n_components_final",
        "global_rejects",
        "edge_accept_rate",
    ]:
        assert raw.groupby(key)[col].nunique().max() == 1
    embed = raw.drop_duplicates(key).copy()
    assert (
        len(raw) == 3510
        and len(embed) == 840
        and len(embed.query("dataset!='synthetic_control'")) == 780
    )
    embed["same"] = embed.n_components_init == embed.n_components_final
    embed["reject_edge"] = embed.edge_accept_rate < 1
    stats = (
        embed.groupby("method")
        .agg(
            runs=("method", "size"),
            monotone=("energy_monotone", "sum"),
            cg_ok=("cg_converged", "sum"),
            max_cg=("max_cg_rel_residual", "max"),
            same_components=("same", "sum"),
            global_rejects=("global_rejects", "sum"),
            runs_with_edge_rejection=("reject_edge", "sum"),
        )
        .reset_index()
    )
    stats.loc[
        stats.method.isin(["CLARIM-Open", "CLARIM-Macro"]), "runs_with_edge_rejection"
    ] = np.nan
    put(stats, "solver")
    f = get("endpoints")
    ref = get("references")
    assert len(f) == 840 and len(ref) == 2100
    deep = []
    for file in sorted((data / "spatial_benchmark").glob("*_Official_all_raw.tsv")):
        a = pd.read_table(file)
        a = a[a.slice_id.isin(f["sample"])].rename(
            columns=dict(
                slice_id="sample",
                donor_id="donor",
                clustering_head="head",
                macro_f1="macro",
                n_pred_clusters="k",
                n_true_clusters="k_true",
                k_abs_error="k_error",
            )
        )
        assert len(a) == 420
        a.method = a.method.str.replace("_Official", "")
        deep.append(
            a[
                [
                    "sample",
                    "donor",
                    "head",
                    "method",
                    "seed",
                    "k_true",
                    "k",
                    "k_error",
                    "macro",
                    "ari",
                    "nmi",
                ]
            ]
        )
    allrows = pd.concat([f, ref, *deep], ignore_index=True)
    assert (
        len(allrows) == 4200
        and allrows.groupby(["sample", "seed", "head"]).method.nunique().eq(10).all()
    )
    assert allrows.groupby("sample").donor.nunique().max() == 1
    assert allrows.groupby("sample").k_true.nunique().max() == 1
    historical = allrows[~allrows.donor.isin(["HBRC1", "Br5292"])].copy()
    cols = [
        "macro",
        "ari",
        "strict12",
        "rare5",
        "island_iou",
        "island_hit",
        "split",
        "merge",
        "k",
        "k_true",
        "k_error",
        "large_kept",
        "cut_f1",
        "false_cut",
        "missed_cut",
        "nmi",
    ]
    avg = donors(historical, ["method", "head"], cols)
    put(avg, "by_donor")
    put(avg.groupby(["head", "method"], as_index=False)[cols].mean(), "summary")
    put(
        historical.groupby(["method", "head", "post"], dropna=False)
        .size()
        .reset_index(name="n"),
        "post_actions",
    )
    pairs = []
    for head, t in avg.groupby("head"):
        base = t[t.method == "REALM"].set_index("donor")[cols]
        for method, sub in t.groupby("method"):
            if method == "REALM":
                continue
            delta = base - sub.set_index("donor")[cols]
            for col in cols:
                if delta[col].notna().any():
                    pairs.append(
                        dict(head=head, versus=method, metric=col, **boot(delta[col]))
                    )
    tests = pd.DataFrame(pairs)
    for selection, tag in [
        (
            (tests.versus == "Initial")
            & (tests["head"] == "leiden_estimated_k")
            & tests.metric.isin(
                ["ari", "macro", "strict12", "island_iou", "split", "merge", "k_error"]
            ),
            "internal7",
        ),
        (
            (tests.versus != "Initial")
            & (tests["head"] == "leiden_estimated_k")
            & tests.metric.isin(["ari", "macro"]),
            "comparators16",
        ),
    ]:
        tests.loc[selection, "family"] = tag
        tests.loc[selection, "holm"] = adjust(tests.loc[selection, "p"].values)
    put(tests, "contrasts")
    x = raw.rename(
        columns=dict(slice_id="sample", clustering_head="head", macro_f1="macro")
    )
    x = x[x["sample"].isin(historical["sample"])].copy()
    x["donor"] = x["sample"].map(historical.set_index("sample").donor.to_dict())
    x = x[x["head"].isin(f["head"])]
    x["method"] = x.method.map(
        {
            "CLARIM": "REALM",
            "CLARIM-Open": "Initial",
            "CLARIM-EdgeBasis": "no_affine",
            "CLARIM-Edge": "edge_only",
            "CLARIM-Macro": "no_edges",
            "CLARIM-Raw": "Raw",
        }
    )
    chk = f.merge(
        x,
        on=["sample", "donor", "head", "method", "seed"],
        suffixes=("", "_old"),
        validate="1:1",
    )
    assert len(chk) == 640
    put(
        chk.assign(
            deviation=(chk.macro - chk.macro_old).abs(),
            ari_deviation=(chk.ari - chk.ari_old).abs(),
        )
        .groupby(["method", "head"], as_index=False)
        .agg(
            n=("seed", "size"),
            mae=("deviation", "mean"),
            max_abs=("deviation", "max"),
            ari_max=("ari_deviation", "max"),
        ),
        "reproduction",
    )
    if (d / "ablations.tsv").exists():
        ab = pd.concat(
            [
                get("ablations"),
                historical[
                    (historical["head"] == "leiden_estimated_k")
                    & historical.method.isin(["REALM", "Initial"])
                ],
            ]
        )
        assert len(ab) == 880
        b = donors(ab, ["method"], cols)
        put(b.groupby("method", as_index=False)[cols].mean(), "ablations_summary")
        put(b, "ablations_donors")
    if (d / "biology.tsv").exists():
        a = get("biology")
        a = a[~a.donor.isin(["HBRC1", "Br5292"])]
        bio = donors(a, ["method", "kind"], ["k", "r2", "coord", "null", "null95"])
        put(bio, "marker_donors")
        rows = []
        for name, sub in bio.groupby("method"):
            for contrast in ["coord", "null"]:
                rows.append(
                    dict(
                        method=name, comparison=contrast, **boot(sub.r2 - sub[contrast])
                    )
                )
        rows.append(
            dict(
                method="REALM",
                comparison="Initial",
                **boot(
                    bio.pivot(index="donor", columns="method", values="r2").eval(
                        "REALM-Initial"
                    )
                ),
            )
        )
        put(pd.DataFrame(rows), "marker_contrasts")
    if (d / "simulation.tsv").exists():
        sims = get("simulation")
        sims["multi"] = (sims.k > 1).astype(float)
        put(
            sims.groupby(["scenario", "target", "method"], as_index=False)[
                cols[:-1] + ["multi"]
            ].mean(),
            "sim_summary",
        )
    if (d / "cells.tsv").exists():
        c = get("cells")
        c["dataset"] = c["sample"].str.split("_").str[0]
        put(
            c.groupby(["dataset", "method"], as_index=False)[
                ["k", "k_true", "macro", "ari", "split", "merge", "heldout"]
            ].mean(),
            "cell_summary",
        )
    if (d / "crc.tsv").exists():
        c = get("crc")
        put(
            c.groupby(["head", "method", "sample"], as_index=False)[cols[:-1]]
            .mean()
            .groupby(["head", "method"], as_index=False)[cols[:-1]]
            .mean(),
            "crc_summary",
        )


def additional():
    for f in ["guard_historical", "guard_sim"]:
        if not (d / (f + ".tsv")).exists():
            continue
        x = get(f)
        cols = [
            "strict12",
            "island_iou",
            "k",
            "multi",
            "split",
            "merge",
            "macro",
            "ari",
        ]
        if f.endswith("sim"):
            x = x.groupby(["sample", "target", "method"])[cols].mean()
        else:
            x = (
                x.groupby(["iteration", "method", "donor", "sample"])[cols]
                .mean()
                .groupby(level=[0, 1, 2])
                .mean()
                .groupby(level=[0, 1])
                .mean()
            )
        put(x.reset_index(), f + "_summary")

    st = get("stability")
    put(
        st.groupby(["head", "method", "donor"])[["stability", "k_sd"]]
        .mean()
        .groupby(level=[0, 1])
        .mean()
        .reset_index(),
        "stability_summary",
    )
    by = get("size_donors")
    put(
        by.groupby(["head", "method", "size"], as_index=False).mean(numeric_only=True),
        "size_summary",
    )
    if (d / "crc.tsv").exists():
        crc = get("crc")
        assert (
            crc["sample"].nunique() == 32
            and not crc.duplicated(["sample", "method", "head", "seed"]).any()
        )
        a = crc[crc["head"] == "leiden_estimated_k"]
        assert len(a) == 32 * 3 * 7 and a.groupby("sample").n.nunique().max() == 1
        assert a.groupby("sample").annotated.min().min() > 0
        paired = a.groupby(["sample", "method"])[
            [
                "macro",
                "ari",
                "strict12",
                "split",
                "merge",
                "island_iou",
                "k",
                "k_true",
                "n",
                "annotated",
            ]
        ].mean()
        table = paired.loc[(slice(None), "REALM"), :].droplevel("method") - paired.loc[
            (slice(None), "Initial"), :
        ].droplevel("method")
        put(table.reset_index(), "crc_changes")
        put(paired.reset_index(), "crc_tiles")
        print(
            "CRC",
            a.groupby("sample").n.first().sum(),
            a.groupby("sample").annotated.first().sum(),
            table.count().to_dict(),
        )


if __name__ == "__main__":
    main()
    additional()
