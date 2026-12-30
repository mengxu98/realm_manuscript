import argparse
from pathlib import Path

import pandas as pd
import numpy as np

from summarize_g5_replay import (
    NC,
    NC10,
    PRIMARY,
    KEY,
    cohort_means,
    stats,
    internal_stats,
    matched,
    paired,
    donors,
)


def validate(root):
    expected = {
        "g5_frozen": (
            "internal_scores.tsv",
            "region_sensitivity.tsv",
            "structure_scan.tsv",
            "unified_26sections_all_methods_g5.tsv",
            "cscc_grid.tsv",
            "solver_trace.tsv",
            "noise_ablation.tsv",
        ),
        "g5_partitions": (
            "manifest.tsv",
            "markers.tsv",
            "scan.tsv",
            "scores.tsv",
        ),
    }
    for folder, names in expected.items():
        base = root / folder
        missing = [name for name in names if not (base / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing inputs in {folder}: {', '.join(missing)}")


def contrasts(regions, scan, own):
    keys = ["sample", "seed", "method"]
    v = regions[regions.res != -1].merge(
        scan, on=keys + ["res", "donor"], validate="one_to_one"
    )
    u = regions[regions.res == -1].merge(
        own[own.protocol == "auto_leiden"], on=keys + ["donor"], validate="one_to_one"
    )
    for frame, n in ((v, 2880), (u, 240)):
        if len(frame) != n:
            raise ValueError("Missing region scores")
        np.testing.assert_allclose(
            frame.component, frame.island_iou, rtol=0, atol=1e-12
        )
    fields = ["sample", "donor", "seed"]
    out = []
    for method in ["Initial", "Init_dual"]:
        for kind, g in (("automatic", u), ("count", v)):
            p = g[g.method == "REALM"].merge(
                g[g.method == method], on=fields + (["k"] if kind == "count" else [])
            )
            for metric in ["component", "attached", "cluster", "null_iou"]:
                cols = [metric + "_x", metric + "_y"]
                q = p.dropna(subset=cols)
                m = (
                    q.groupby(fields)[cols]
                    .mean()
                    .groupby(level=[0, 1])
                    .mean()
                    .groupby(level=1)
                    .mean()
                )
                out.append(
                    dict(
                        method=method,
                        rule=kind,
                        metric=metric,
                        pairs=len(p),
                        valid=len(q),
                        **paired(m.iloc[:, 0], m.iloc[:, 1]),
                    )
                )
    return pd.DataFrame(out)


def build(root, out):
    validate(root)
    frozen = root / "g5_frozen"
    old = root / "unified_g5"
    primary = pd.read_table(frozen / "unified_26sections_all_methods_g5.tsv")
    own = pd.read_table(frozen / "internal_scores.tsv")
    scan = pd.read_table(frozen / "structure_scan.tsv")
    for d, n, last in [
        (primary, 6240, "protocol"),
        (own, 6980, "protocol"),
        (scan, 11520, "res"),
    ]:
        if (
            len(d) != n
            or d.duplicated(KEY[:-1] + [last]).any()
            or not d.groupby(KEY[:-1]).size().eq(12 if last == "res" else 4).all()
        ):
            raise ValueError("Invalid grid")
    for d, filename, keys in [
        (primary, "scores", KEY),
        (scan, "scan", ["sample", "seed", "method", "res"]),
    ]:
        plotted = pd.read_table(root / "g5_partitions" / (filename + ".tsv"))
        pd.testing.assert_frame_equal(
            d[plotted.columns].sort_values(keys).reset_index(drop=True),
            plotted.sort_values(keys).reset_index(drop=True),
            atol=1e-12,
            rtol=0,
        )
    results = dict(
        zip(
            ["external_cohorts", "ranks", "leave_one_out", "external_tests"],
            stats(primary, "unified"),
        )
    )
    results["internal_tests"] = internal_stats(own, "unified")
    results["structure_tests"] = matched(scan, "unified")
    results["region_tests"] = contrasts(
        pd.read_table(frozen / "region_sensitivity.tsv"), scan, own
    )
    full = pd.concat(
        [primary, own[~own.method.isin(primary.method.unique())]], ignore_index=True
    )
    both = full[full.cohort.isin(["DLPFC_noncal", "DLPFC_cal"])].assign(
        cohort="DLPFC_all"
    )
    cm = cohort_means(pd.concat([full, both], ignore_index=True))
    results["cohorts"] = cm
    results["six_cohorts"] = (
        cm[cm.cohort.isin(NC)]
        .groupby(["method", "protocol"]).filter(lambda x: x.cohort.nunique() == len(NC))
        .groupby(["method", "protocol"])[["macro", "ari", "nmi"]]
        .mean()
        .reset_index()
    )
    table = cm[cm.method.isin(PRIMARY) & (cm.protocol == "auto_leiden")].pivot(
        index="method", columns="cohort", values="macro"
    )[NC + ["HBRC1"]]
    for proto, label, metrics in [
        ("auto_leiden", "Auto", ["macro", "ari", "nmi"]),
        ("exact_leiden", "Target K", ["macro", "ari"]),
    ]:
        for metric in metrics:
            r = results["ranks"]
            table[label + " " + ("F1" if metric == "macro" else metric.upper())] = r[
                (r.protocol == proto) & (r.metric == metric)
            ].set_index("method")["mean"]
    results["main_table"] = table.reset_index()
    edges = pd.read_table(old / "part1_core_edges.tsv")
    core = edges[edges.donor.isin(NC10 + ["Br5292"])]

    def avg(df, cols):
        return donors(df, cols).groupby(level=0).mean()

    mech = avg(core[core.donor.isin(NC10)], ["ce", "auroc_e"]).rename(
        columns={"ce": "Ce_10", "auroc_e": "AUROCe_10"}
    )
    mech["Ce_10"] *= 100
    for k, s in [
        ("11", core),
        ("D12", core[core.cohort.str.startswith("DLPFC")]),
        ("H8", core[core.cohort == "HER2st"]),
    ]:
        mech["AUROCe_" + k] = avg(s, ["auroc_e"]).auroc_e
    for proto, metric, label, mask in [
        ("auto_leiden", "macro", "AutoF1_10", own.donor.isin(NC10)),
        ("auto_leiden", "island_iou", "IoU_10", own.donor.isin(NC10)),
        ("gmm_oracle_k", "macro", "GMM_10", own.donor.isin(NC10)),
        ("auto_leiden", "macro", "HBRC1_Auto", own.cohort == "HBRC1"),
        ("exact_leiden", "macro", "HBRC1_Exact", own.cohort == "HBRC1"),
    ]:
        mech[label] = avg(own[mask & (own.protocol == proto)], [metric])[metric]
    if len(mech) != 14 or mech.isna().any().any():
        raise ValueError("Incomplete mechanism panel")
    results["mechanisms"] = mech.reset_index()
    cc = pd.read_table(frozen / "cscc_grid.tsv")
    group = ["sample", "donor", "seed", "method"]
    methods = ["REALM", "Initial", "GraphPCA", "PCA", "BANKSY_0.2", "BANKSY_0.8"]
    grid = {("auto_leiden", 0)}
    grid.update((p, k) for p in ("matched_leiden", "matched_kmeans") for k in (6, 9, 12))
    units = cc[["sample", "donor", "n"]].drop_duplicates()
    if (
        len(units) != 12
        or units["sample"].nunique() != 12
        or units.n.sum() != 8671
        or set(units.donor) != {"P2", "P5", "P9", "P10"}
        or not units.groupby("donor").size().eq(3).all()
        or set(cc.seed) != {11, 19, 29, 41, 53}
        or set(cc.method) != set(methods)
        or set(zip(cc.protocol, cc.ref_k)) != grid
        or len(cc) != 2520
        or cc.isna().any().any()
        or cc.duplicated(group + ["protocol", "ref_k"]).any()
        or not cc.loc[cc.ref_k > 0, "k"].equals(cc.loc[cc.ref_k > 0, "ref_k"])
    ):
        raise ValueError("Incomplete or nonmatching cSCC grid")
    metrics = ["k", "marker_r2", "image_r2", "cut_rate"]
    by = ["protocol", "method", "ref_k"]
    cc_donor = cc.groupby(by + ["donor"], as_index=False)[metrics].mean()
    results["cscc_donors"] = cc_donor
    results["cscc_counts"] = cc_donor.groupby(by, as_index=False)[metrics].mean()
    results["cscc"] = cc_donor.groupby(by[:2], as_index=False)[metrics].mean()
    noise = pd.read_table(frozen / "noise_ablation.tsv")
    keys = ["sample", "cohort", "donor", "seed", "input_hash"]
    shared = ["macro", "ari", "nmi", "k", "island_iou"]
    replay = noise[noise.spatial_noise_kappa == 1.5]
    reference = own[(own.protocol == "auto_leiden") & (own.method == "REALM")]
    if (
        len(noise) != 260
        or set(noise.spatial_noise_kappa) != {0, 1.5}
        or noise.duplicated(keys + ["spatial_noise_kappa"]).any()
        or len(noise[keys].drop_duplicates()) != 130
        or not noise.loc[noise.r2_self >= 0.19, "max_embedding_change"].eq(0).all()
    ):
        raise ValueError("Invalid spatial temperature ablation")
    pd.testing.assert_frame_equal(
        replay.set_index(keys)[shared].sort_index(), reference.set_index(keys)[shared].sort_index(),
        check_dtype=False, atol=1e-12, rtol=0,
    )
    noise["method"] = np.where(noise.spatial_noise_kappa == 1.5, "REALM", "No_noise")
    noise["protocol"] = "auto_leiden"
    results["temperature_cohorts"] = cohort_means(noise)
    by_donor = donors(noise[noise.donor.isin(NC10)], shared)
    results["temperature_donors"] = pd.DataFrame(
        [dict(metric=col, **paired(by_donor.loc["REALM", col], by_donor.loc["No_noise", col]))
         for col in shared]
    )
    trace = pd.read_table(frozen / "solver_trace.tsv", float_precision="round_trip")
    ids = ["sample", "seed"]
    trace = trace.sort_values(ids + ["iteration"])
    runs = trace.groupby(ids)
    if (
        len(trace) != 650 or len(runs) != 130
        or trace.isna().any().any()
        or not trace.iteration.eq(runs.cumcount() + 1).all()
        or not runs.size().eq(5).all()
        or not trace.embedding_max_abs_diff.eq(0).all()
        or not trace.rollback.eq((trace.proposal > trace.prior + 1e-8).astype(int)).all()
        or not trace.recorded.eq(trace.prior.where(trace.rollback.eq(1), trace.proposal)).all()
        or not (runs.recorded.shift().fillna(trace.prior) == trace.prior).all()
    ):
        raise ValueError("Invalid solver trace")
    finals = trace[trace.iteration == 5].merge(
        own[(own.method == "REALM") & (own.protocol == "auto_leiden")],
        on=ids + ["input_hash"], validate="one_to_one",
    )
    if len(finals) != 130:
        raise ValueError("Unmatched solver input")
    np.testing.assert_allclose(finals.recorded, finals.energy, atol=1e-9, rtol=0)
    diag = []
    for field in ("rollback", "edge_accepted", "cg_converged", "components_ok"):
        diag.append(dict(archive="solver_trace", field=field, records=len(trace),
                         zero=int(trace[field].eq(0).sum()), one=int(trace[field].eq(1).sum())))
    for name, n, cols in [
        ("part2b_sensitivity_13cfg", 1365, ["mono", "cg_ok", "comp_ok"]),
        ("part2b_traj_30round", 840, ["mono"]),
    ]:
        d = pd.read_table(old / (name + ".tsv"))
        if len(d) != n or d[cols].isna().any().any():
            raise ValueError(name)
        for field in cols:
            diag.append(
                dict(
                    archive=name,
                    field=field,
                    records=n,
                    zero=(d[field] == 0).sum(),
                    one=(d[field] == 1).sum(),
                )
            )
    results["diagnostics"] = pd.DataFrame(diag)
    out.mkdir(parents=True, exist_ok=True)
    for name, d in results.items():
        d.to_csv(out / (name + ".tsv"), sep="\t", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        validate(args.root)
    else:
        build(args.root, args.out or args.root / "g5_summary")
