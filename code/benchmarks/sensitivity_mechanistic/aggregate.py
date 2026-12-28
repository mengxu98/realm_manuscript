from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results"
SENS = Path(sys.argv[1]) if len(sys.argv) > 1 else RES / "sensitivity_mechanistic"
OUT = SENS / "summary"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS5 = [11, 19, 29, 41, 53]
DLPFC_ALL = ["Br5292", "Br5595", "Br8100"]
DLPFC_NONCAL = ["Br5595", "Br8100"]
HER2_ALL = [
    "HER2_A",
    "HER2_B",
    "HER2_C",
    "HER2_D",
    "HER2_E",
    "HER2_F",
    "HER2_G",
    "HER2_H",
]
NONCAL_10 = DLPFC_NONCAL + HER2_ALL
FULL_11 = DLPFC_ALL + HER2_ALL


def donor_agg(df, cols, group_cols):
    s = df.groupby(group_cols + ["donor", "sample"])[cols].mean().reset_index()
    return s.groupby(group_cols + ["donor"])[cols].mean().reset_index()


def donor_boot(delta, seed=7141):
    delta = np.asarray(delta, dtype=float)
    delta = delta[~np.isnan(delta)]
    n = len(delta)
    if n == 0:
        return dict(n=0, mean=np.nan, lo=np.nan, hi=np.nan, up=0, down=0, p_sign=np.nan)
    rng = np.random.default_rng(seed)
    boot = rng.choice(delta, (20000, n)).mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    if n <= 12:
        signs = np.array(np.meshgrid(*[[-1, 1]] * n)).T.reshape(-1, n)
        null = (signs * delta[None, :]).mean(axis=1)
        p_sign = float(np.mean(np.abs(null) >= abs(delta.mean()) - 1e-12))
    else:
        p_sign = np.nan
    return dict(
        n=n,
        mean=float(delta.mean()),
        lo=float(lo),
        hi=float(hi),
        up=int((delta > 1e-9).sum()),
        down=int((delta < -1e-9).sum()),
        p_sign=p_sign,
    )


def summarize_main_table():
    ep = pd.read_table(RES / "final_validation" / "endpoints.tsv")
    rf = pd.read_table(RES / "final_validation" / "references.tsv")
    dfs = [
        ep[
            [
                "sample",
                "donor",
                "seed",
                "method",
                "head",
                "macro",
                "ari",
                "nmi",
                "strict12",
                "island_iou",
            ]
        ],
        rf[
            [
                "sample",
                "donor",
                "seed",
                "method",
                "head",
                "macro",
                "ari",
                "nmi",
                "strict12",
                "island_iou",
            ]
        ],
    ]
    for fn, mname in [
        ("GraphST_Official_all_raw.tsv", "GraphST"),
        ("SEDR_Official_all_raw.tsv", "SEDR"),
        ("STAGATE_Official_all_raw.tsv", "STAGATE"),
    ]:
        g = pd.read_table(RES / "spatial_benchmark" / fn)
        g = g[g["slice_id"].isin(ep["sample"].unique())].copy()
        g = g.rename(
            columns={
                "slice_id": "sample",
                "donor_id": "donor",
                "clustering_head": "head",
                "macro_f1": "macro",
            }
        )
        g["method"] = mname
        g["strict12"] = np.nan
        g["island_iou"] = np.nan
        dfs.append(
            g[
                [
                    "sample",
                    "donor",
                    "seed",
                    "method",
                    "head",
                    "macro",
                    "ari",
                    "nmi",
                    "strict12",
                    "island_iou",
                ]
            ]
        )
    all21 = pd.concat(dfs, ignore_index=True)

    rows = []
    for tag, donors in [
        ("DLPFC_12", DLPFC_ALL),
        ("DLPFC_8", DLPFC_NONCAL),
        ("HER2st_8", HER2_ALL),
        ("HBRC1", ["HBRC1"]),
        ("NonCal_10", NONCAL_10),
        ("Full_11", FULL_11),
    ]:
        sub = all21[all21["donor"].isin(donors)]
        d = donor_agg(
            sub, ["macro", "ari", "nmi", "strict12", "island_iou"], ["method", "head"]
        )
        m = (
            d.groupby(["method", "head"])[
                ["macro", "ari", "nmi", "strict12", "island_iou"]
            ]
            .mean()
            .reset_index()
        )
        m.insert(0, "cohort", tag)
        rows.append(m)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(
        OUT / "table1_split_cohorts.tsv", sep="\t", index=False, float_format="%.6g"
    )
    return out


def summarize_mechanistic_and_frozen():
    old_e = pd.read_table(RES / "audit_verification" / "mech_edges.tsv")
    new_e = pd.read_table(SENS / "mech_edges.tsv")
    edges = pd.concat([old_e, new_e], ignore_index=True)
    end_idx = edges.groupby(["sample", "donor", "seed", "method"])[
        "iteration"
    ].transform("max")
    edges_end = edges[edges["iteration"] == end_idx].copy()

    old_h = pd.read_table(SENS / "audit_mech_heads.tsv")
    new_h = pd.read_table(SENS / "mech_heads.tsv")
    heads = pd.concat([old_h, new_h], ignore_index=True)

    old_sc = pd.read_table(SENS / "audit_mech_scan.tsv")
    new_sc = pd.read_table(SENS / "mech_scan.tsv")
    scan = pd.concat([old_sc, new_sc], ignore_index=True)
    legacy = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2)
    auto = scan[scan["resolution"].isin(legacy)].copy()
    auto = auto.loc[auto.groupby(["sample", "donor", "seed", "method"])["sil"].idxmax()]

    old_st = pd.read_table(RES / "audit_verification" / "mech_stability.tsv")
    new_st = pd.read_table(SENS / "mech_stab.tsv")
    stab = pd.concat([old_st, new_st], ignore_index=True)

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
    summary_rows = []
    for tag, donors in [
        ("NonCal_10", NONCAL_10),
        ("Full_11", FULL_11),
        ("DLPFC_12", DLPFC_ALL),
        ("DLPFC_8", DLPFC_NONCAL),
        ("HER2st_8", HER2_ALL),
        ("HBRC1", ["HBRC1"]),
    ]:
        ed = donor_agg(edges_end[edges_end["donor"].isin(donors)], e_cols, ["method"])
        ad = donor_agg(
            auto[auto["donor"].isin(donors)],
            ["macro", "ari", "strict12", "island_iou", "k", "split"],
            ["method"],
        )
        gd = donor_agg(
            heads[(heads["donor"].isin(donors)) & (heads["head"] == "gmm_oracle_k")],
            ["macro", "ari"],
            ["method"],
        ).rename(columns={"macro": "gmm_f1", "ari": "gmm_ari"})
        xd = donor_agg(
            heads[(heads["donor"].isin(donors)) & (heads["head"] == "leiden_exact_k")],
            ["macro", "ari"],
            ["method"],
        ).rename(columns={"macro": "exact_f1", "ari": "exact_ari"})
        st = (
            stab[stab["donor"].isin(donors)]
            .groupby(["method", "donor", "sample"])["cross_seed_ari"]
            .mean()
            .groupby(["method", "donor"])
            .mean()
            .reset_index()
        )
        m = (
            ed.groupby("method")[e_cols]
            .mean()
            .join(
                ad.groupby("method")[
                    ["macro", "ari", "strict12", "island_iou", "k", "split"]
                ].mean()
            )
            .join(gd.groupby("method")[["gmm_f1", "gmm_ari"]].mean())
            .join(xd.groupby("method")[["exact_f1", "exact_ari"]].mean())
            .join(st.groupby("method")[["cross_seed_ari"]].mean())
            .reset_index()
        )
        m.insert(0, "cohort", tag)
        summary_rows.append(m)
    msum = pd.concat(summary_rows, ignore_index=True)
    msum.to_csv(
        OUT / "mechanistic_unified_summary.tsv",
        sep="\t",
        index=False,
        float_format="%.6g",
    )

    pair_rows = []
    for tag, donors in [
        ("NonCal_10", NONCAL_10),
        ("Full_11", FULL_11),
        ("HER2st_8", HER2_ALL),
        ("DLPFC_12", DLPFC_ALL),
    ]:
        ed = donor_agg(
            edges_end[edges_end["donor"].isin(donors)],
            ["auroc_e", "auprc_e", "cross_e", "auroc_s"],
            ["method"],
        )
        ad = donor_agg(
            auto[auto["donor"].isin(donors)],
            ["macro", "ari", "strict12", "island_iou"],
            ["method"],
        )
        comb = ed.merge(ad, on=["method", "donor"], how="inner")
        for left_m, right_m in [
            ("full_adaptive", "frozen_P0"),
            ("frozen_P0", "edge_basis"),
            ("full_adaptive", "edge_basis"),
            ("full_adaptive", "centroid_r0"),
            ("full_adaptive", "uncoupled_r3"),
            ("full_adaptive", "fixed_graph_conv"),
            ("full_adaptive", "sharp_neff_conv"),
            ("full_adaptive", "initial"),
        ]:
            dl = comb[comb["method"] == left_m].set_index("donor").sort_index()
            dr = comb[comb["method"] == right_m].set_index("donor").sort_index()
            common = dl.index.intersection(dr.index)
            for col in [
                "auroc_e",
                "auprc_e",
                "cross_e",
                "auroc_s",
                "macro",
                "ari",
                "strict12",
                "island_iou",
            ]:
                b = donor_boot(dl.loc[common, col] - dr.loc[common, col])
                pair_rows.append(
                    dict(
                        cohort=tag,
                        left=left_m,
                        right=right_m,
                        metric=col,
                        left_val=float(dl.loc[common, col].mean()),
                        right_val=float(dr.loc[common, col].mean()),
                        **b,
                    )
                )
    mpair = pd.DataFrame(pair_rows)
    mpair.to_csv(
        OUT / "mechanistic_paired_contrasts.tsv",
        sep="\t",
        index=False,
        float_format="%.6g",
    )

    old_l = pd.read_table(RES / "audit_verification" / "mech_long30.tsv")
    new_l = pd.read_table(SENS / "mech_long30.tsv")
    long30 = pd.concat([old_l, new_l], ignore_index=True)
    lcols = [
        "energy",
        "subspace_delta",
        "eff_e",
        "cross_e",
        "auroc_e",
        "k",
        "macro",
        "ari",
        "strict12",
        "split",
    ]
    lrows = []
    for tag, donors in [
        ("NonCal_10", NONCAL_10),
        ("Full_11", FULL_11),
        ("DLPFC_12", DLPFC_ALL),
        ("HER2st_8", HER2_ALL),
    ]:
        ld = donor_agg(long30[long30["donor"].isin(donors)], lcols, ["iteration"])
        lm = ld.groupby("iteration")[lcols].mean().reset_index()
        lm.insert(0, "cohort", tag)
        lrows.append(lm)
    pd.concat(lrows, ignore_index=True).to_csv(
        OUT / "long30_unified.tsv", sep="\t", index=False, float_format="%.6g"
    )
    return msum, mpair


def summarize_sensitivity():
    df = pd.read_table(SENS / "param_sensitivity_all21.tsv")
    cols = [
        "auroc_e0",
        "auroc_e",
        "delta_auroc_e",
        "auprc_e",
        "cross_e",
        "eff_e",
        "auroc_s",
        "energy_monotone",
        "max_pos_dE",
        "n_iters_run",
        "n_accepted_rounds",
        "n_step_rej",
        "n_edge_rej",
        "cg_converged",
        "max_cg_res",
        "final_rel_z_change",
        "auto_k",
        "auto_macro",
        "auto_ari",
        "auto_strict12",
        "auto_island_iou",
        "auto_split",
        "exact_macro",
        "exact_ari",
    ]
    df["exact_fb"] = (df["exact_fallback"] != "none").astype(float)
    df["comp_ok"] = (df["n_comp_init"] == df["n_comp_final"]).astype(float)
    cols_all = cols + ["exact_fb", "comp_ok"]

    rows = []
    for tag, donors in [
        ("DLPFC_12", DLPFC_ALL),
        ("DLPFC_8", DLPFC_NONCAL),
        ("DLPFC_Br5292", ["Br5292"]),
        ("HER2st_8", HER2_ALL),
        ("HBRC1", ["HBRC1"]),
        ("NonCal_10", NONCAL_10),
    ]:
        sub = df[df["donor"].isin(donors)]
        d = donor_agg(sub, cols_all, ["config", "param", "level"])
        m = d.groupby(["config", "param", "level"])[cols_all].mean().reset_index()
        m.insert(0, "cohort", tag)
        rows.append(m)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(
        OUT / "sensitivity_summary.tsv", sep="\t", index=False, float_format="%.6g"
    )
    return df, out


def summarize_readout_5seed():
    p0 = pd.read_table(SENS / "p0_readout_labeled.tsv")
    br = pd.read_table(SENS / "br5292_readout.tsv")
    p0_5 = p0[p0["seed"].isin(SEEDS5)].copy()
    common_cols = [
        "cohort",
        "donor",
        "sample",
        "seed",
        "graph",
        "protocol",
        "macro",
        "ari",
        "island_iou",
        "cut_f1",
        "false_cut",
        "missed_cut",
        "k",
        "fallback",
    ]
    comb = pd.concat([p0_5[common_cols], br[common_cols]], ignore_index=True)
    comb = comb[comb["protocol"].isin(["exact_k", "auto_sil"])].copy()

    rows = []
    for tag, donors in [
        ("DLPFC_12", DLPFC_ALL),
        ("DLPFC_8", DLPFC_NONCAL),
        ("HER2st_8", HER2_ALL),
        ("NonCal_10", NONCAL_10),
        ("Full_11", FULL_11),
    ]:
        sub = comb[comb["donor"].isin(donors)]
        d = donor_agg(
            sub, ["macro", "ari", "island_iou", "cut_f1", "k"], ["protocol", "graph"]
        )
        m = (
            d.groupby(["protocol", "graph"])[
                ["macro", "ari", "island_iou", "cut_f1", "k"]
            ]
            .mean()
            .reset_index()
        )
        m.insert(0, "cohort", tag)
        rows.append(m)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(
        OUT / "readout_5seed_summary.tsv", sep="\t", index=False, float_format="%.6g"
    )

    lodo_rows = []
    for tag, donors in [
        ("HER2st_8", HER2_ALL),
        ("NonCal_10", NONCAL_10),
        ("Full_11", FULL_11),
    ]:
        sub = comb[(comb["donor"].isin(donors)) & (comb["protocol"] == "exact_k")]
        d = donor_agg(sub, ["macro", "ari"], ["graph"])
        for ga, gb in [
            ("Z_locbw_sym", "Z_euclid_paper"),
            ("AT", "A0"),
            ("AT", "Z_euclid_paper"),
        ]:
            a = d[d["graph"] == ga].set_index("donor")
            b = d[d["graph"] == gb].set_index("donor")
            diff = a["macro"] - b["macro"]
            lodo = [float(diff.drop(idx).mean()) for idx in diff.index]
            st = donor_boot(diff.values)
            lodo_rows.append(
                dict(
                    cohort=tag,
                    comp=f"{ga}_vs_{gb}",
                    full_diff=float(diff.mean()),
                    lodo_min=min(lodo),
                    lodo_max=max(lodo),
                    min_drop_donor=str(diff.index[int(np.argmin(lodo))]),
                    max_drop_donor=str(diff.index[int(np.argmax(lodo))]),
                    lo=st["lo"],
                    hi=st["hi"],
                    p_sign=st["p_sign"],
                    up=st["up"],
                    n=st["n"],
                )
            )
    lodo_df = pd.DataFrame(lodo_rows)
    lodo_df.to_csv(
        OUT / "readout_5seed_lodo.tsv", sep="\t", index=False, float_format="%.6g"
    )
    return out, lodo_df


if __name__ == "__main__":
    summarize_main_table()
    msum, mpair = summarize_mechanistic_and_frozen()
    sdf, ssum = summarize_sensitivity()
    rout, lodo = summarize_readout_5seed()

    print(
        "=== 1. FROZEN_P0 & MECHANISTIC (NonCal_10 & Full_11 & DLPFC_12 & HER2st_8) ==="
    )
    for tag in ("NonCal_10", "Full_11", "DLPFC_12", "HER2st_8", "HBRC1"):
        sub = msum[msum["cohort"] == tag].set_index("method")
        keep = [
            m
            for m in [
                "initial",
                "sharp_neff_conv",
                "fixed_graph_conv",
                "edge_basis",
                "uncoupled_r3",
                "frozen_P0",
                "centroid_r0",
                "centroid_edge_only",
                "fixed_r1",
                "full_adaptive",
                "fixed_r3",
            ]
            if m in sub.index
        ]
        print(f"\n--- {tag} ---")
        print(
            sub.loc[
                keep,
                [
                    "auroc_e",
                    "auprc_e",
                    "cross_e",
                    "macro",
                    "ari",
                    "island_iou",
                    "gmm_f1",
                    "exact_f1",
                ],
            ]
            .round(4)
            .to_string()
        )

    print(
        "\n=== 2. KEY PAIRED CONTRASTS (FULL vs FROZEN_P0 & FROZEN_P0 vs EDGE_BASIS) ==="
    )
    subp = mpair[
        mpair["left"].isin(["full_adaptive", "frozen_P0"])
        & mpair["right"].isin(["frozen_P0", "edge_basis", "centroid_r0"])
        & mpair["metric"].isin(["auroc_e", "cross_e", "macro", "island_iou"])
    ]
    print(
        subp[
            [
                "cohort",
                "left",
                "right",
                "metric",
                "left_val",
                "right_val",
                "mean",
                "lo",
                "hi",
                "up",
                "n",
                "p_sign",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\n=== 3. SENSITIVITY INTEGRITY (1,365 FITS) ===")
    print(
        "total_fits:",
        len(sdf),
        "mono%:",
        100 * sdf["energy_monotone"].mean(),
        "cg_ok%:",
        100 * sdf["cg_converged"].mean(),
        "comp_ok%:",
        100 * (sdf["n_comp_init"] == sdf["n_comp_final"]).mean(),
        "max_pos_dE:",
        sdf["max_pos_dE"].max(),
        "max_cg_res:",
        sdf["max_cg_res"].max(),
        "total_step_rej:",
        int(sdf["n_step_rej"].sum()),
        "min_accepted_rounds:",
        int(sdf["n_accepted_rounds"].min()),
        "mean_accepted_rounds:",
        round(float(sdf["n_accepted_rounds"].mean()), 3),
    )
    for tag in ("DLPFC_8", "HER2st_8", "DLPFC_12", "HBRC1"):
        print(f"\n--- Sensitivity {tag} ---")
        sub = ssum[ssum["cohort"] == tag].set_index("config")
        print(
            sub[
                [
                    "auroc_e",
                    "delta_auroc_e",
                    "auto_macro",
                    "auto_ari",
                    "auto_k",
                    "exact_macro",
                    "exact_ari",
                    "n_accepted_rounds",
                    "n_step_rej",
                ]
            ]
            .round(4)
            .to_string()
        )

    print("\n=== 4. 5-SEED READOUT & LEAVE-ONE-DONOR-OUT ===")
    for tag in ("DLPFC_12", "DLPFC_8", "HER2st_8", "NonCal_10"):
        print(f"\n--- Readout 5-seed {tag} (exact_k) ---")
        sub = rout[(rout["cohort"] == tag) & (rout["protocol"] == "exact_k")].set_index(
            "graph"
        )
        print(
            sub.loc[
                [
                    g
                    for g in [
                        "Z_euclid_paper",
                        "Z_locbw_sym",
                        "A0",
                        "AT",
                        "Ae0",
                        "AeT",
                        "Z_T_kmeans",
                    ]
                    if g in sub.index
                ],
                ["macro", "ari", "island_iou", "cut_f1"],
            ]
            .round(4)
            .to_string()
        )
    print("\n--- Leave-one-donor-out ---")
    print(lodo.round(4).to_string(index=False))
