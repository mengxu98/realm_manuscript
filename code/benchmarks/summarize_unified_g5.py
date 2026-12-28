import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
NC10 = [
    "Br5595",
    "Br8100",
    "HER2_A",
    "HER2_B",
    "HER2_C",
    "HER2_D",
    "HER2_E",
    "HER2_F",
    "HER2_G",
    "HER2_H",
]


def _donor_equal(df: pd.DataFrame, group_cols, val_cols):
    s = df.groupby(group_cols + ["donor", "sample"], as_index=False)[val_cols].mean()
    d = s.groupby(group_cols + ["donor"], as_index=False)[val_cols].mean()
    return d.groupby(group_cols, as_index=False)[val_cols].mean()


def _exact_signflip_p(delta: np.ndarray) -> float:
    n = len(delta)
    if n == 0:
        return 1.0
    obs = abs(float(np.mean(delta)))
    if n <= 16:
        signs = np.array(
            [
                [(1 if (mask >> i) & 1 else -1) for i in range(n)]
                for mask in range(1 << n)
            ],
            dtype=np.float64,
        )
        means = np.abs((signs @ delta) / float(n))
        return float(np.mean(means >= obs - 1e-12))
    rng = np.random.default_rng(7141)
    signs = rng.choice([-1.0, 1.0], size=(20000, n))
    means = np.abs((signs @ delta) / float(n))
    return float(np.mean(means >= obs - 1e-12))


def summarize_all(uni_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    p1 = pd.read_table(uni_dir / "part1_core_g5_scores.tsv")
    pe = pd.read_table(uni_dir / "part1_core_edges.tsv")
    base = pd.read_table(uni_dir / "baselines_26sections_g5.tsv")
    sens = pd.read_table(uni_dir / "part2b_sensitivity_13cfg.tsv")
    traj = pd.read_table(uni_dir / "part2b_traj_30round.tsv")
    scan = pd.read_table(uni_dir / "part2b_structure_scan_g5.tsv")
    cscc = pd.read_table(uni_dir / "part2_cscc_g5.tsv")

    # 1. unified_26sections_all_methods_g5.tsv (100% cache-free merge from primary raw TSVs)
    cols_u = [
        "sample",
        "cohort",
        "donor",
        "seed",
        "method",
        "protocol",
        "macro",
        "ari",
        "nmi",
        "n_clusters",
        "split",
        "merge",
        "false_cut",
        "missed_cut",
        "cut_f1",
        "island_iou",
    ]
    p1_main = p1[p1["method"].isin(["REALM", "Initial", "Fixed_v1"])].copy()

    def _load_ext_g5(path: Path, rename_map=None) -> pd.DataFrame:
        df = pd.read_table(path)
        if "graph" in df.columns:
            keep = (df["graph"] == "G5_umap_fuzzy") | df["protocol"].isin(
                ["gmm_oracle_k", "kmeans_oracle_k"]
            )
            df = df[keep].copy()
        if rename_map:
            df["method"] = df["method"].replace(rename_map)
        df = df[~df["method"].isin(["REALM", "Initial", "Fixed_v1"])].copy()
        for c in cols_u:
            if c not in df.columns:
                df[c] = np.nan
        return df[cols_u]

    res_root = uni_dir.parent

    def _resolve_aux(rel: str) -> Path:
        cand = res_root / rel
        return cand if cand.exists() else ROOT / "results" / rel

    ext_frames = [
        _load_ext_g5(
            _resolve_aux("graph_readout/partA_graphs.tsv"),
            {"CellCharter_agg": "CellCharter"},
        ),
        _load_ext_g5(_resolve_aux("graph_readout/GraphST_graphs.tsv")),
        _load_ext_g5(_resolve_aux("graph_readout/STAGATE_graphs.tsv")),
        _load_ext_g5(_resolve_aux("graph_readout/SEDR_graphs.tsv")),
        _load_ext_g5(
            _resolve_aux("tessera_comparison/tessera_26sections_default.tsv"),
            {"Tessera_tile_max50_min5": "Tessera"},
        ),
    ]
    ext_clean = pd.concat(ext_frames, ignore_index=True)
    for c in cols_u:
        if c not in p1_main.columns:
            p1_main[c] = np.nan
    all26 = pd.concat([p1_main[cols_u], ext_clean[cols_u]], ignore_index=True)
    # Hard integrity assertions (zero silent partial rebuilds)
    expected_methods = {
        "REALM",
        "Initial",
        "Fixed_v1",
        "GraphPCA",
        "BANKSY_0.2",
        "BANKSY_0.8",
        "CellCharter",
        "PCA",
        "STAGATE",
        "GraphST",
        "SEDR",
        "Tessera",
    }
    assert set(all26["method"].unique()) == expected_methods, (
        f"Method mismatch: {set(all26['method'].unique())}"
    )
    assert len(all26) == 6240, (
        f"Expected 6240 rows (26 sections x 5 seeds x 12 methods x 4 protocols), got {len(all26)}"
    )
    assert not all26.duplicated(
        subset=["sample", "seed", "method", "protocol"]
    ).any(), "Duplicate keys in all26!"
    all26.to_csv(
        out_dir / "unified_26sections_all_methods_g5.tsv", sep="\t", index=False
    )

    # 2. summary_tableS2.tsv (13-config sensitivity scan)
    sens_rows = []
    cfg_order = [
        "default",
        "lam_0.5x",
        "lam_2.0x",
        "gamma_0.5x",
        "gamma_2.0x",
        "beta_0.5x",
        "beta_2.0x",
        "eta_e_0.5x",
        "eta_e_2.0x",
        "eta_s_0.5x",
        "eta_s_2.0x",
        "omega_0.4",
        "omega_0.8",
    ]
    for cfg in cfg_order:
        sc = sens[sens["cfg"] == cfg]
        row = {"cfg": cfg}
        for tag, mask in [
            ("DLPFC_8", sc["cohort"] == "DLPFC_noncal"),
            ("HER2st_8", sc["cohort"] == "HER2st"),
            ("DLPFC_12", sc["cohort"].isin(["DLPFC_cal", "DLPFC_noncal"])),
            ("HBRC1", sc["cohort"] == "HBRC1"),
        ]:
            sub = sc[mask]
            agg = _donor_equal(sub, ["cfg"], ["delta_auroc", "auroc_e", "ce"])
            row[f"{tag}_dauc"] = float(agg["delta_auroc"].iloc[0])
            row[f"{tag}_auroc"] = float(agg["auroc_e"].iloc[0])
            row[f"{tag}_ce"] = 100.0 * float(agg["ce"].iloc[0])
        sens_rows.append(row)
    pd.DataFrame(sens_rows).to_csv(
        out_dir / "summary_tableS2.tsv", sep="\t", index=False
    )

    # 3. summary_tableS3.tsv (DLPFC_12, DLPFC_8, HER2st_8, HBRC1)
    meth_order = [
        "REALM",
        "Initial",
        "GraphPCA",
        "BANKSY_0.2",
        "BANKSY_0.8",
        "CellCharter",
        "PCA",
        "STAGATE",
        "GraphST",
        "SEDR",
        "Tessera",
    ]
    s3_rows = []
    for ctag, mask in [
        ("DLPFC_12", all26["cohort"].isin(["DLPFC_cal", "DLPFC_noncal"])),
        ("DLPFC_8", all26["cohort"] == "DLPFC_noncal"),
        ("HER2st_8", all26["cohort"] == "HER2st"),
        ("HBRC1", all26["cohort"] == "HBRC1"),
    ]:
        sub = all26[mask]
        agg = _donor_equal(sub, ["method", "protocol"], ["macro", "ari"])
        for m in meth_order:
            if m not in set(agg["method"]):
                continue
            r = {"cohort": ctag, "method": m}
            for p_key, p_name in [
                ("auto", "auto_leiden"),
                ("exact", "exact_leiden"),
                ("gmm", "gmm_oracle_k"),
                ("km", "kmeans_oracle_k"),
            ]:
                hit = agg[(agg["method"] == m) & (agg["protocol"] == p_name)]
                r[f"{p_key}_f1"] = float(hit["macro"].iloc[0]) if len(hit) else np.nan
                r[f"{p_key}_ari"] = float(hit["ari"].iloc[0]) if len(hit) else np.nan
            s3_rows.append(r)
    pd.DataFrame(s3_rows).to_csv(out_dir / "summary_tableS3.tsv", sep="\t", index=False)

    # 4. summary_tableS4_spatial.tsv (XeniumROI, STARmap, MouseBrain, Melanoma)
    s4_rows = []
    for ctag in ["XeniumROI", "STARmap", "MouseBrain", "Melanoma"]:
        sub = all26[all26["cohort"] == ctag]
        agg = _donor_equal(sub, ["method", "protocol"], ["macro", "ari", "nmi"])
        for m in meth_order:
            if m not in set(agg["method"]):
                continue
            r = {"cohort": ctag, "method": m}
            for p_key, p_name in [
                ("auto", "auto_leiden"),
                ("exact", "exact_leiden"),
                ("gmm", "gmm_oracle_k"),
                ("km", "kmeans_oracle_k"),
            ]:
                hit = agg[(agg["method"] == m) & (agg["protocol"] == p_name)]
                r[f"{p_key}_f1"] = float(hit["macro"].iloc[0]) if len(hit) else np.nan
                r[f"{p_key}_ari"] = float(hit["ari"].iloc[0]) if len(hit) else np.nan
                r[f"{p_key}_nmi"] = float(hit["nmi"].iloc[0]) if len(hit) else np.nan
            s4_rows.append(r)
    pd.DataFrame(s4_rows).to_csv(
        out_dir / "summary_tableS4_spatial.tsv", sep="\t", index=False
    )

    # 5. summary_tableS5.tsv (mechanistic ablation ladder on 10 non-cal donors + 11 donors + HBRC1)
    s5_rows = []
    pref_order = [
        "Initial",
        "Init_dual",
        "Fixed_graph",
        "Fixed_v1",
        "Uncoupled",
        "Edge_basis",
        "Frozen_P0",
        "Centroid",
        "No_Schatten",
        "No_EB",
        "No_Gate",
        "Core_noDual",
        "Dual_XWg",
        "REALM",
    ]
    present_m = list(dict.fromkeys(pe["method"].tolist()))
    v_order = [m for m in pref_order if m in present_m] + [
        m for m in present_m if m not in pref_order
    ]
    for m in v_order:
        em = pe[pe["method"] == m]
        pm = p1[p1["method"] == m]
        e10 = _donor_equal(
            em[em["donor"].isin(NC10)],
            ["method"],
            ["ce", "cs", "auroc_e", "auprc_e", "auroc_s", "p_changed"],
        )
        e11 = _donor_equal(
            em[em["cohort"].isin(["DLPFC_cal", "DLPFC_noncal", "HER2st"])],
            ["method"],
            ["auroc_e"],
        )
        ed12 = _donor_equal(
            em[em["cohort"].isin(["DLPFC_cal", "DLPFC_noncal"])],
            ["method"],
            ["auroc_e"],
        )
        eh8 = _donor_equal(em[em["cohort"] == "HER2st"], ["method"], ["auroc_e"])

        p10_au = _donor_equal(
            pm[(pm["donor"].isin(NC10)) & (pm["protocol"] == "auto_leiden")],
            ["method"],
            ["macro", "strict12", "island_iou"],
        )
        p10_gm = _donor_equal(
            pm[(pm["donor"].isin(NC10)) & (pm["protocol"] == "gmm_oracle_k")],
            ["method"],
            ["macro"],
        )
        hb_au = pm[(pm["cohort"] == "HBRC1") & (pm["protocol"] == "auto_leiden")][
            "macro"
        ].mean()
        hb_ex = pm[(pm["cohort"] == "HBRC1") & (pm["protocol"] == "exact_leiden")][
            "macro"
        ].mean()
        s5_rows.append(
            dict(
                method=m,
                Ce_10=100.0 * float(e10["ce"].iloc[0]),
                Cs_10=100.0 * float(e10["cs"].iloc[0]),
                AUROCe_10=float(e10["auroc_e"].iloc[0]),
                AUPRCe_10=float(e10["auprc_e"].iloc[0]),
                AUROCs_10=float(e10["auroc_s"].iloc[0]),
                AutoF1_10=float(p10_au["macro"].iloc[0]),
                SmallF1_10=float(p10_au["strict12"].iloc[0]),
                IoU_10=float(p10_au["island_iou"].iloc[0]),
                AUROCe_11=float(e11["auroc_e"].iloc[0]),
                AUROCe_D12=float(ed12["auroc_e"].iloc[0]),
                AUROCe_H8=float(eh8["auroc_e"].iloc[0]),
                GMM_10=float(p10_gm["macro"].iloc[0]),
                HBRC1_Auto=float(hb_au),
                HBRC1_Exact=float(hb_ex),
                p_chg_frac=float(e10["p_changed"].iloc[0])
                if np.isfinite(e10["p_changed"].iloc[0])
                else np.nan,
            )
        )
    pd.DataFrame(s5_rows).to_csv(out_dir / "summary_tableS5.tsv", sep="\t", index=False)

    # 6. summary_tableS6.tsv (30-round trajectory)
    s6_rows = []
    for rd in sorted(traj["round"].unique()):
        tr = traj[traj["round"] == rd]
        t10 = _donor_equal(
            tr[tr["donor"].isin(NC10)],
            ["round"],
            ["ce", "cs", "auroc_e", "auroc_s", "k", "auto_f1", "auto_ari"],
        )
        t11 = _donor_equal(
            tr[tr["cohort"].isin(["DLPFC_cal", "DLPFC_noncal", "HER2st"])],
            ["round"],
            ["auroc_e", "auto_f1"],
        )
        s6_rows.append(
            dict(
                round=int(rd),
                Ce_pct=100.0 * float(t10["ce"].iloc[0]),
                Cs_pct=100.0 * float(t10["cs"].iloc[0]),
                AUROCe_10=float(t10["auroc_e"].iloc[0]),
                AUROCs_10=float(t10["auroc_s"].iloc[0]),
                K_10=float(t10["k"].iloc[0]),
                AutoF1_10=float(t10["auto_f1"].iloc[0]),
                AutoARI_10=float(t10["auto_ari"].iloc[0]),
                AUROCe_11=float(t11["auroc_e"].iloc[0]),
                AutoF1_11=float(t11["auto_f1"].iloc[0]),
            )
        )
    pd.DataFrame(s6_rows).to_csv(out_dir / "summary_tableS6.tsv", sep="\t", index=False)

    # 7. summary_tableS7_structure_g5.tsv (paired matched-count, matched-cut & matched-split contrasts on 10 non-cal donors)
    sc_nc = scan[scan["donor"].isin(NC10)].copy()
    tess_scan_path = _resolve_aux("tessera_comparison/tessera_structure_scan.tsv")
    if tess_scan_path.exists() and "Tessera" not in set(sc_nc["method"]):
        t_df = pd.read_table(tess_scan_path)
        t_df = t_df[t_df["donor"].isin(NC10)]
        sc_nc = pd.concat([sc_nc, t_df], ignore_index=True)
    measures = [
        "k",
        "split",
        "merge",
        "large_kept",
        "false_cut",
        "missed_cut",
        "cut_f1",
        "macro",
        "ari",
        "strict12",
        "island_iou",
    ]
    s7_rows = []
    others = [m for m in sc_nc["method"].unique() if m != "REALM"]
    for other in others:
        for rule in ("count", "cut0.02", "split0.05", "split0.20"):
            pair_recs = []
            for (smp, dnr, sd), grp in sc_nc.groupby(["sample", "donor", "seed"]):
                a = grp[grp["method"] == "REALM"]
                b = grp[grp["method"] == other]
                if len(a) == 0 or len(b) == 0:
                    continue
                if rule == "count":
                    cost = np.abs(
                        a["k"].to_numpy()[:, None] - b["k"].to_numpy()[None, :]
                    ).astype(float)
                    lim = 0.0
                elif rule.startswith("cut"):
                    cost = np.abs(
                        a["false_cut"].to_numpy()[:, None]
                        - b["false_cut"].to_numpy()[None, :]
                    )
                    lim = float(rule[3:])
                else:
                    cost = np.abs(
                        a["split"].to_numpy()[:, None] - b["split"].to_numpy()[None, :]
                    )
                    lim = float(rule[5:])
                ii, jj = np.where(cost <= lim + 1e-12)
                for i_idx, j_idx in zip(ii, jj):
                    ra, rb = a.iloc[i_idx], b.iloc[j_idx]
                    rec = dict(sample=smp, donor=dnr, seed=sd)
                    for m in measures:
                        rec[f"left_{m}"] = float(ra[m])
                        rec[f"right_{m}"] = float(rb[m])
                    pair_recs.append(rec)
            if not pair_recs:
                continue
            pdf = pd.DataFrame(pair_recs)
            cols_lr = [f"{side}_{m}" for side in ("left", "right") for m in measures]
            runs = pdf.groupby(["sample", "donor", "seed"], as_index=False)[
                cols_lr
            ].mean()
            donors = (
                runs.groupby(["donor", "sample"], as_index=False)[cols_lr]
                .mean()
                .groupby("donor", as_index=False)[cols_lr]
                .mean()
            )
            for m in measures:
                vals = donors[[f"left_{m}", f"right_{m}"]].dropna()
                delta = (vals[f"left_{m}"] - vals[f"right_{m}"]).to_numpy(
                    dtype=np.float64
                )
                if len(delta) == 0:
                    continue
                rng = np.random.default_rng(7141)
                bs = rng.choice(delta, size=(20000, len(delta))).mean(axis=1)
                lo, hi = np.quantile(bs, [0.025, 0.975])
                s7_rows.append(
                    dict(
                        other=other,
                        rule=rule,
                        metric=m,
                        n_donors=int(len(delta)),
                        n_runs=int(len(runs)),
                        n_pairs=int(len(pdf)),
                        left_mean=float(vals[f"left_{m}"].mean()),
                        right_mean=float(vals[f"right_{m}"].mean()),
                        change=float(delta.mean()),
                        lo=float(lo),
                        hi=float(hi),
                        n_pos=int(np.sum(delta > 1e-12)),
                        p_signflip=_exact_signflip_p(delta),
                    )
                )
    s7_df = pd.DataFrame(s7_rows)
    assert "Tessera" in set(s7_df["other"]), (
        "Missing Tessera rows in structure scan; run G5 Tessera scan first."
    )
    s7_df.to_csv(out_dir / "summary_tableS7_structure_g5.tsv", sep="\t", index=False)

    # 8. summary_tableS9_cscc.tsv (4 patients equal-weighted across 12 sections)
    pcol = "donor" if "donor" in cscc.columns else "patient"
    s9 = (
        cscc.groupby(["protocol", "method", pcol, "sample"], as_index=False)[
            ["k", "marker_r2", "image_r2", "cut_rate"]
        ]
        .mean()
        .groupby(["protocol", "method", pcol], as_index=False)[
            ["k", "marker_r2", "image_r2", "cut_rate"]
        ]
        .mean()
        .groupby(["protocol", "method"], as_index=False)[
            ["k", "marker_r2", "image_r2", "cut_rate"]
        ]
        .mean()
    )
    s9.to_csv(out_dir / "summary_tableS9_cscc.tsv", sep="\t", index=False)
    print(f"Generated all 8 summary tables in {out_dir}")


def summarize_smoke(uni_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    p1 = pd.read_table(uni_dir / "part1_core_g5_scores.tsv")
    pe = pd.read_table(uni_dir / "part1_core_edges.tsv")
    agg = p1.groupby(["sample", "cohort", "method", "protocol"], as_index=False)[
        ["k", "macro", "ari", "nmi", "strict12", "island_iou", "split", "false_cut"]
    ].mean()
    eagg = pe.groupby(["sample", "method"], as_index=False)[
        ["auroc_e", "ce", "auroc_s", "mono", "cg_ok", "wall"]
    ].mean()
    merged = agg.merge(eagg, on=["sample", "method"], how="left")
    merged.to_csv(out_dir / "summary_smoke.tsv", sep="\t", index=False)
    print(
        f"Generated smoke summary ({len(merged)} rows) in {out_dir / 'summary_smoke.tsv'}"
    )


if __name__ == "__main__":
    smoke_mode = "--smoke" in sys.argv
    pos_args = [a for a in sys.argv[1:] if a != "--smoke"]
    default_root = Path(os.environ.get("REALM_OUT_DIR", str(ROOT / "results")))
    u = Path(pos_args[0]) if len(pos_args) > 0 else default_root / "unified_g5"
    o = Path(pos_args[1]) if len(pos_args) > 1 else u
    if smoke_mode:
        summarize_smoke(u, o)
    else:
        summarize_all(u, o)
