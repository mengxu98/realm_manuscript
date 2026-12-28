from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

legacy = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2)
keys = ["sample", "donor", "seed"]
measures = "k macro ari strict12 rare5 island_iou split merge large_kept false_cut missed_cut cut_f1".split()


def donor_boot(delta, seed=7141):
    delta = np.asarray(delta, dtype=float)
    delta = delta[~np.isnan(delta)]
    n = len(delta)
    if n == 0:
        return dict(n=0, mean=np.nan, lo=np.nan, hi=np.nan, up=0, down=0)
    rng = np.random.default_rng(seed)
    boot = rng.choice(delta, (20000, n)).mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(
        n=n,
        mean=float(delta.mean()),
        lo=float(lo),
        hi=float(hi),
        up=int((delta > 1e-9).sum()),
        down=int((delta < -1e-9).sum()),
    )


def match_pair(a, b, mode):
    if mode == "count":
        x = a.loc[a.groupby("k").sil.idxmax()]
        y = b.loc[b.groupby("k").sil.idxmax()]
        shared = np.intersect1d(x.k, y.k)
        return x[x.k.isin(shared)].sort_values("k"), y[y.k.isin(shared)].sort_values(
            "k"
        )
    limit = 0.02
    cost = np.abs(a["false_cut"].values[:, None] - b["false_cut"].values[None, :])
    i, j = linear_sum_assignment(np.where(cost <= limit, cost, 100.0))
    ok = cost[i, j] <= limit
    return a.iloc[i[ok]], b.iloc[j[ok]]


def donor_agg(df, cols, group_cols):
    s = df.groupby(group_cols + ["donor", "sample"])[cols].mean().reset_index()
    return s.groupby(group_cols + ["donor"])[cols].mean().reset_index()


def main():
    d = Path(".")
    scan = pd.read_table(d / "mech_scan.tsv")
    heads = pd.read_table(d / "mech_heads.tsv")
    edges = pd.read_table(d / "mech_edges.tsv")
    long30 = pd.read_table(d / "mech_long30.tsv")
    stab = pd.read_table(d / "mech_stability.tsv")
    hp = pd.read_table(d / "hard_prune_clean.tsv")
    cscc = pd.read_table(d / "cscc_matched_leiden.tsv")
    markers = pd.read_table(d / "marker_strict_nonhvg.tsv")

    t2 = scan[~scan.is_dev].copy()
    auto = t2[t2.resolution.isin(legacy)]
    auto_best = auto.loc[auto.groupby(keys + ["method"]).sil.idxmax()]
    auto_d = donor_agg(
        auto_best,
        measures
        + ["eff_e", "cross_e", "auroc_e", "auprc_e", "eff_s", "cross_s", "auroc_s"],
        ["method"],
    )
    stab_t2 = (
        stab[~stab.is_dev]
        .groupby(["method", "donor", "sample"])["cross_seed_ari"]
        .mean()
        .groupby(["method", "donor"])
        .mean()
        .reset_index()
    )
    auto_d = auto_d.merge(stab_t2, on=["method", "donor"], how="left")
    auto_summary = (
        auto_d.groupby("method")[
            measures
            + [
                "eff_e",
                "cross_e",
                "auroc_e",
                "auprc_e",
                "eff_s",
                "cross_s",
                "auroc_s",
                "cross_seed_ari",
            ]
        ]
        .mean()
        .reset_index()
    )
    auto_summary.to_csv(
        d / "summary_tier2_auto.tsv", sep="\t", index=False, float_format="%.6g"
    )

    hbrc = scan[scan.donor == "HBRC1"]
    hbrc_auto = hbrc[hbrc.resolution.isin(legacy)]
    hbrc_auto = hbrc_auto.loc[hbrc_auto.groupby(keys + ["method"]).sil.idxmax()]
    hbrc_heads = heads[heads.donor == "HBRC1"]
    hbrc_sum = (
        hbrc_heads.groupby(["head", "method"])[
            ["macro", "ari", "strict12", "cut_f1", "false_cut", "missed_cut"]
        ]
        .mean()
        .reset_index()
    )
    hbrc_sum.to_csv(
        d / "summary_hbrc1_heads.tsv", sep="\t", index=False, float_format="%.6g"
    )

    t2_heads = heads[~heads.is_dev]
    t2_heads_d = donor_agg(
        t2_heads,
        ["macro", "ari", "strict12", "island_iou", "cut_f1", "false_cut", "missed_cut"],
        ["head", "method"],
    )
    t2_heads_sum = (
        t2_heads_d.groupby(["head", "method"])[
            [
                "macro",
                "ari",
                "strict12",
                "island_iou",
                "cut_f1",
                "false_cut",
                "missed_cut",
            ]
        ]
        .mean()
        .reset_index()
    )
    t2_heads_sum.to_csv(
        d / "summary_tier2_heads.tsv", sep="\t", index=False, float_format="%.6g"
    )

    pair_rows = []
    comparisons = [
        ("full_adaptive", "initial"),
        ("full_adaptive", "fixed_graph_conv"),
        ("full_adaptive", "edge_basis"),
        ("full_adaptive", "centroid_r0"),
        ("full_adaptive", "centroid_edge_only"),
        ("full_adaptive", "fixed_r1"),
        ("full_adaptive", "fixed_r3"),
        ("full_adaptive", "uncoupled_r3"),
        ("full_adaptive", "sharp_neff_1step"),
        ("full_adaptive", "sharp_neff_conv"),
        ("centroid_r0", "edge_basis"),
        ("centroid_r0", "fixed_graph_conv"),
        ("edge_basis", "fixed_graph_conv"),
        ("fixed_graph_conv", "initial"),
        ("sharp_neff_conv", "fixed_graph_conv"),
    ]
    for left_m, right_m in comparisons:
        for mode in ("count", "cut0.02"):
            prows = []
            for key, blk in t2.groupby(keys):
                a = blk[blk.method == left_m]
                b = blk[blk.method == right_m]
                x, y = match_pair(a, b, mode)
                if len(x) == 0:
                    continue
                for (_, rx), (_, ry) in zip(x.iterrows(), y.iterrows()):
                    row = dict(sample=key[0], donor=key[1], seed=key[2])
                    for m in measures:
                        row["l_" + m] = rx[m]
                        row["r_" + m] = ry[m]
                    prows.append(row)
            if not prows:
                continue
            pdf = pd.DataFrame(prows)
            cols = [p + m for p in ("l_", "r_") for m in measures]
            seed_m = pdf.groupby(keys)[cols].mean().reset_index()
            don_m = (
                seed_m.groupby(["donor", "sample"])[cols]
                .mean()
                .groupby("donor")
                .mean()
                .reset_index()
            )
            for m in measures:
                st = donor_boot(don_m["l_" + m] - don_m["r_" + m])
                pair_rows.append(
                    dict(
                        left=left_m,
                        right=right_m,
                        rule=mode,
                        metric=m,
                        runs=len(seed_m),
                        left_val=float(don_m["l_" + m].mean()),
                        right_val=float(don_m["r_" + m].mean()),
                        **st,
                    )
                )
    pd.DataFrame(pair_rows).to_csv(
        d / "summary_paired.tsv", sep="\t", index=False, float_format="%.6g"
    )

    edges_t2 = edges[~edges.is_dev].copy()
    end_idx = edges_t2.groupby(keys + ["method"]).iteration.transform("max")
    edges_end = edges_t2[edges_t2.iteration == end_idx]
    e_cols = [
        "eff_e",
        "cross_e",
        "auroc_e",
        "auprc_e",
        "eff_s",
        "cross_s",
        "auroc_s",
        "auprc_s",
    ]
    e_don = donor_agg(edges_end, e_cols, ["method"])
    e_don.groupby("method")[e_cols].mean().reset_index().to_csv(
        d / "summary_tier2_edges.tsv", sep="\t", index=False, float_format="%.6g"
    )

    epair_rows = []
    for left_m, right_m in comparisons:
        dl = e_don[e_don.method == left_m].set_index("donor").sort_index()
        dr = e_don[e_don.method == right_m].set_index("donor").sort_index()
        common = dl.index.intersection(dr.index)
        for m in e_cols:
            st = donor_boot(dl.loc[common, m] - dr.loc[common, m])
            epair_rows.append(
                dict(
                    left=left_m,
                    right=right_m,
                    metric=m,
                    left_val=float(dl.loc[common, m].mean()),
                    right_val=float(dr.loc[common, m].mean()),
                    **st,
                )
            )
    pd.DataFrame(epair_rows).to_csv(
        d / "summary_tier2_edges_paired.tsv", sep="\t", index=False, float_format="%.6g"
    )

    her2_h1 = edges[edges["sample"] == "her2st_H1"]
    h1_end = her2_h1[
        her2_h1.iteration
        == her2_h1.groupby(["seed", "method"]).iteration.transform("max")
    ]
    h1_agg = h1_end.groupby("method")[e_cols].agg(["mean", "std"])
    h1_agg.columns = [f"{a}_{b}" for a, b in h1_agg.columns]
    h1_agg.reset_index().to_csv(
        d / "summary_her2_h1_sameseed_edges.tsv",
        sep="\t",
        index=False,
        float_format="%.6g",
    )

    hbrc_e = edges[edges["donor"] == "HBRC1"]
    hbrc_end = hbrc_e[
        hbrc_e.iteration
        == hbrc_e.groupby(["seed", "method"]).iteration.transform("max")
    ]
    hbrc_agg = hbrc_end.groupby("method")[e_cols].agg(["mean", "std"])
    hbrc_agg.columns = [f"{a}_{b}" for a, b in hbrc_agg.columns]
    hbrc_agg.reset_index().to_csv(
        d / "summary_hbrc1_sameseed_edges.tsv",
        sep="\t",
        index=False,
        float_format="%.6g",
    )

    long_cols = [
        "energy",
        "rel_energy_drop",
        "subspace_delta",
        "eff_e",
        "cross_e",
        "auroc_e",
        "eff_s",
        "cross_s",
        "auroc_s",
        "k",
        "macro",
        "ari",
        "strict12",
        "island_iou",
        "split",
        "false_cut",
        "missed_cut",
        "cut_f1",
    ]
    long_d = donor_agg(long30, long_cols, ["iteration"])
    long_d.groupby("iteration")[long_cols].mean().reset_index().to_csv(
        d / "summary_long30.tsv", sep="\t", index=False, float_format="%.6g"
    )

    hp_sum = (
        hp.groupby(["tier", "dataset", "head", "method"])[
            [
                "macro",
                "ari",
                "n_comp_init",
                "n_comp_final",
                "energy_monotone",
                "cg_converged",
            ]
        ]
        .mean()
        .reset_index()
    )
    hp_sum.to_csv(
        d / "summary_hard_prune.tsv", sep="\t", index=False, float_format="%.6g"
    )

    cscc_d = donor_agg(cscc, ["k", "cut", "marker", "image"], ["head", "method"])
    cscc_sum = (
        cscc_d.groupby(["head", "method"])[["k", "cut", "marker", "image"]]
        .mean()
        .reset_index()
    )
    cscc_sum.to_csv(
        d / "summary_cscc_matched.tsv", sep="\t", index=False, float_format="%.6g"
    )
    cscc_d.to_csv(
        d / "summary_cscc_by_donor.tsv", sep="\t", index=False, float_format="%.6g"
    )

    mk_all = (
        markers.groupby(["dataset", "method"])["kruskal_H"]
        .mean()
        .reset_index()
        .assign(subset="all_genes")
    )
    mk_non = (
        markers[~markers.is_hvg]
        .groupby(["dataset", "method"])["kruskal_H"]
        .mean()
        .reset_index()
        .assign(subset="strict_non_hvg")
    )
    mk_four = (
        markers[
            (markers.dataset == "HER2_H1")
            & (markers.gene.isin(["CD74", "CD3D", "FASN", "MUC1"]))
        ]
        .groupby(["dataset", "method"])["kruskal_H"]
        .mean()
        .reset_index()
        .assign(subset="her2_4_cited")
    )
    pd.concat([mk_all, mk_non, mk_four], ignore_index=True).to_csv(
        d / "summary_markers_strict.tsv", sep="\t", index=False, float_format="%.6g"
    )

    print("SUMMARY_DONE", flush=True)


if __name__ == "__main__":
    main()
