import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
V2 = RES / "benchmark_runs"

REALM_VARS = {"CLARIM", "CLARIM-EdgeBasis", "CLARIM-Edge", "CLARIM-Macro", "CLARIM-Open", "CLARIM-Raw"}


def _donor_equal_summary(df: pd.DataFrame) -> pd.DataFrame:
    mcols = [
        "macro_f1", "micro_f1", "balanced_accuracy", "ari", "ami", "nmi",
        "thin_domain_mean_f1", "n_pred_clusters", "k_abs_error",
        "stavag_boundary_contrast", "stavag_adj_r2", "embed_wall_seconds",
    ]
    sl = df.groupby(["clustering_head", "method", "donor_id", "slice_id"], as_index=False)[mcols].mean()
    dn = sl.groupby(["clustering_head", "method", "donor_id"], as_index=False)[mcols].mean()
    out = dn.groupby(["clustering_head", "method"], as_index=False)[mcols].mean()
    nd = dn.groupby(["clustering_head", "method"])["donor_id"].nunique().reset_index(name="n_donors")
    out = out.merge(nd, on=["clustering_head", "method"])
    cols = ["clustering_head", "method", "n_donors"] + mcols
    return out[cols]


def _replace_master(target_tsv: Path, new_sub: pd.DataFrame) -> pd.DataFrame:
    old = pd.read_csv(target_tsv, sep="\t")
    keep = old[~old["method"].isin(REALM_VARS)].copy()
    add = _donor_equal_summary(new_sub)
    for col in keep.columns:
        if col not in add.columns:
            add[col] = np.nan
    merged = pd.concat([keep, add[keep.columns]], ignore_index=True)
    merged.to_csv(target_tsv, sep="\t", index=False)
    return merged


def main() -> None:
    df_sp = pd.read_csv(V2 / "spatial_all_raw.tsv", sep="\t")
    her2_map = {"A1": "HER2_A", "B1": "HER2_B", "C1": "HER2_C", "D1": "HER2_D", "E1": "HER2_E", "F1": "HER2_F", "G2": "HER2_G", "H1": "HER2_H"}
    m_h2 = df_sp["dataset"] == "her2st"
    df_sp.loc[m_h2, "donor_id"] = df_sp.loc[m_h2, "donor_id"].map(her2_map).fillna(df_sp.loc[m_h2, "donor_id"])
    df_sp.loc[m_h2, "dataset"] = "her2st_breast_cancer"
    df_sw = pd.read_csv(V2 / "dlpfc_leiden_sweep.tsv", sep="\t")
    df_sc = pd.read_csv(V2 / "scrna_all_raw.tsv", sep="\t")
    df_sg = pd.read_csv(V2 / "scrna_geom.tsv", sep="\t")
    df_iso_sc = pd.read_csv(V2 / "isolated_scaling.tsv", sep="\t")
    df_iso_coh = pd.read_csv(V2 / "isolated_cohorts.tsv", sep="\t")
    df_iso_ws = pd.read_csv(V2 / "isolated_wholeslide.tsv", sep="\t")

    sp_dir = RES / "spatial_benchmark"
    ab_dir = RES / "ablation_calibration"
    mech_dir = RES / "mechanism_biology"
    sc_dir = RES / "scrna_crossspecies"
    ws_dir = RES / "wholeslide_scaling"

    _replace_master(sp_dir / "master_xenium_breast_blind.tsv", df_sp[df_sp["dataset"] == "xenium_breast_roi"])
    _replace_master(sp_dir / "master_tier2_dlpfc2_blind.tsv", df_sp[(df_sp["tier"] == "tier2_heldout_validation") & (df_sp["dataset"] == "maynard_dlpfc")])
    _replace_master(sp_dir / "master_starmap_blind.tsv", df_sp[df_sp["dataset"] == "starmap_cortex"])
    if (sp_dir / "master_tier2_her2st8_blind.tsv").is_file():
        _replace_master(sp_dir / "master_tier2_her2st8_blind.tsv", df_sp[df_sp["dataset"] == "her2st_breast_cancer"])
    if (sp_dir / "master_tier2_all10_blind.tsv").is_file():
        _replace_master(sp_dir / "master_tier2_all10_blind.tsv", df_sp[df_sp["tier"].isin(["tier2_heldout_validation", "tier2_ext_her2st"])])

    p5_path = mech_dir / "phase5_p0_spatial_cpu_raw.tsv"
    p5_old = pd.read_csv(p5_path, sep="\t")
    p5_keep = p5_old[~p5_old["method"].isin(REALM_VARS)].copy()
    p5_add = df_sp[df_sp["dataset"].isin(["hbrc1_visium", "maynard_dlpfc", "her2st_breast_cancer", "starmap_cortex"]) & df_sp["clustering_head"].isin(["leiden_exact_k", "gmm_oracle_k", "kmeans_oracle_k", "leiden_estimated_k"])].copy()
    for col in p5_keep.columns:
        if col not in p5_add.columns:
            p5_add[col] = "none" if col == "post_action" else np.nan
    pd.concat([p5_keep, p5_add[p5_keep.columns]], ignore_index=True).to_csv(p5_path, sep="\t", index=False)

    new_sp_path = sp_dir / "new_spatial_cpu_raw.tsv"
    ns_old = pd.read_csv(new_sp_path, sep="\t")
    ns_keep = ns_old[~ns_old["method"].isin(REALM_VARS)].copy()
    ns_add = df_sp[df_sp["dataset"].isin(["mouse_brain_ant1", "melanoma_thrane"])].copy()
    for col in ns_keep.columns:
        if col not in ns_add.columns:
            ns_add[col] = np.nan
    pd.concat([ns_keep, ns_add[ns_keep.columns]], ignore_index=True).to_csv(new_sp_path, sep="\t", index=False)

    df_sw[df_sw["method"] == "A4_Calibrated"].to_csv(ab_dir / "a4_calibrated_leiden_sweep.tsv", sep="\t", index=False)
    sw_base_path = ab_dir / "phase35_leiden_res_sweep.tsv"
    sw_old = pd.read_csv(sw_base_path, sep="\t")
    sw_keep = sw_old[~sw_old["method"].isin(["A4_FullClosedLoop", "A0_OpenLoop", "A2_MacroOnly"])].copy()
    sw_add = df_sw[df_sw["method"].isin(["A4_FullClosedLoop", "A0_OpenLoop", "A2_MacroOnly"])].copy()
    for col in sw_keep.columns:
        if col not in sw_add.columns:
            sw_add[col] = np.nan
    pd.concat([sw_keep, sw_add[sw_keep.columns]], ignore_index=True).to_csv(sw_base_path, sep="\t", index=False)

    t1 = df_sp[df_sp["tier"] == "tier1_dev"].copy()
    cfg_map = {"CLARIM-Open": "A0_OpenLoop", "CLARIM-Raw": "A4_frozen", "CLARIM": "A4_te30_ts50_mres08"}
    t1_sub = t1[t1["method"].isin(cfg_map.keys()) & t1["clustering_head"].isin(["leiden_matched_k", "gmm_oracle_k", "kmeans_oracle_k", "leiden_estimated_k"])].copy()
    t1_sub["config"] = t1_sub["method"].map(cfg_map)
    t1_sl = t1_sub.groupby(["clustering_head", "config", "donor_id", "slice_id"], as_index=False)[["macro_f1", "ari", "nmi", "thin_domain_mean_f1"]].mean()
    t1_dn = t1_sl.groupby(["clustering_head", "config", "donor_id"], as_index=False)[["macro_f1", "ari", "nmi", "thin_domain_mean_f1"]].mean()
    t1_eq = t1_dn.groupby(["clustering_head", "config"], as_index=False)[["macro_f1", "ari", "nmi", "thin_domain_mean_f1"]].mean()
    t1_eq.to_csv(ab_dir / "phase35_gmm_diag_donor_equal.tsv", sep="\t", index=False)

    p15_path = sc_dir / "master_scrna_paul15.tsv"
    p15_old = pd.read_csv(p15_path, sep="\t")
    p15_keep = p15_old[~p15_old["method"].isin(REALM_VARS)].copy()
    p15_raw = df_sc[df_sc["dataset"] == "paul15_scrna"]
    p15_g = df_sg[df_sg["dataset"] == "paul15_scrna"].groupby("method", as_index=False)[["trustworthiness_15", "knn_preservation_15"]].mean()
    p15_add = p15_raw.groupby(["clustering_head", "method"], as_index=False)[["macro_f1", "micro_f1", "ari", "ami", "nmi", "n_pred_clusters", "k_abs_error", "embed_wall_seconds"]].mean()
    p15_add = p15_add.merge(p15_g, on="method", how="left")
    pd.concat([p15_keep, p15_add[p15_keep.columns]], ignore_index=True).to_csv(p15_path, sep="\t", index=False)

    pb_path = sc_dir / "pbmc3k_scrna_raw.tsv"
    pb_old = pd.read_csv(pb_path, sep="\t")
    pb_keep = pb_old[~pb_old["method"].isin(REALM_VARS)].copy()
    pb_add = df_sc[df_sc["dataset"] == "pbmc3k_scrna"].copy()
    for col in pb_keep.columns:
        if col not in pb_add.columns:
            pb_add[col] = np.nan
    pd.concat([pb_keep, pb_add[pb_keep.columns]], ignore_index=True).to_csv(pb_path, sep="\t", index=False)

    pbg_path = sc_dir / "pbmc3k_scrna_geom.tsv"
    pbg_old = pd.read_csv(pbg_path, sep="\t")
    pbg_keep = pbg_old[~pbg_old["method"].isin(REALM_VARS)].copy()
    pbg_add = df_sg[df_sg["dataset"] == "pbmc3k_scrna"].copy()
    for col in pbg_keep.columns:
        if col not in pbg_add.columns:
            pbg_add[col] = np.nan
    pd.concat([pbg_keep, pbg_add[pbg_keep.columns]], ignore_index=True).to_csv(pbg_path, sep="\t", index=False)

    sc_npz = dict(np.load(V2 / "scrna_umaps.npz"))
    sc_meta = json.loads((V2 / "scrna_meta.json").read_text())
    pb_npz_out = {k: v for k, v in sc_npz.items() if k.startswith("pbmc3k__")}
    np.savez_compressed(sc_dir / "pbmc3k_scrna_umap.npz", **pb_npz_out)
    (sc_dir / "pbmc3k_scrna_meta.json").write_text(json.dumps({"pbmc3k__domains": sc_meta["pbmc3k__domains"]}, indent=2))

    old_bio_npz = dict(np.load(mech_dir / "phase5_bio_viz_bundle.npz"))
    new_bio_npz = dict(np.load(V2 / "bio_viz_bundle.npz"))
    old_bio_npz.update(new_bio_npz)
    for k, v in sc_npz.items():
        if k.startswith("paul15__"):
            old_bio_npz[k] = v
    np.savez_compressed(mech_dir / "phase5_bio_viz_bundle.npz", **old_bio_npz)

    old_bio_meta = json.loads((mech_dir / "phase5_bio_viz_meta.json").read_text())
    new_bio_meta = json.loads((V2 / "bio_viz_meta.json").read_text())
    for k, v in new_bio_meta.items():
        if k.endswith("__metrics") and k in old_bio_meta:
            old_bio_meta[k].update(v)
        else:
            old_bio_meta[k] = v
    old_bio_meta["paul15__domains"] = sc_meta["paul15__domains"]
    (mech_dir / "phase5_bio_viz_meta.json").write_text(json.dumps(old_bio_meta, indent=2))

    shutil.copy2(V2 / "edge_purif.tsv", mech_dir / "phase5_edge_purif_controlled.tsv")
    shutil.copy2(V2 / "marker_dotplot.tsv", mech_dir / "phase5_marker_dotplot.tsv")
    kw_path = mech_dir / "phase5_marker_kruskal_by_method.tsv"
    kw_old = pd.read_csv(kw_path, sep="\t")
    kw_keep = kw_old[~kw_old["method"].isin(REALM_VARS)].copy()
    kw_add = pd.read_csv(V2 / "marker_kruskal.tsv", sep="\t")
    pd.concat([kw_keep, kw_add[kw_keep.columns]], ignore_index=True).to_csv(kw_path, sep="\t", index=False)

    df_iso_sc.to_csv(ws_dir / "realm_scaling.tsv", sep="\t", index=False)
    df_iso_coh.to_csv(ws_dir / "realm_cohorts_isolated.tsv", sep="\t", index=False)
    ws_cpp = df_iso_ws[(df_iso_ws["method"] == "CLARIM") & (df_iso_ws["clustering_head"] == "kmeans_oracle_k")].copy()
    ws_cpp = ws_cpp.rename(columns={"embed_wall_s": "cpp_wall_s", "embed_peak_rss_mb": "peak_rss_mb", "macro_f1": "km_macro_f1", "ari": "km_ari", "nmi": "km_nmi"})
    ws_cpp[["cohort", "n_obs", "n_hvg", "seed", "cpp_wall_s", "peak_rss_mb", "total_cg_iters", "max_cg_rel_res", "energy_monotone", "km_macro_f1", "km_ari", "km_nmi"]].to_csv(ws_dir / "realm_wholeslide.tsv", sep="\t", index=False)

    ws_raw_path = ws_dir / "xenium_wholeslide_raw.tsv"
    ws_old = pd.read_csv(ws_raw_path, sep="\t")
    ws_keep = ws_old[~ws_old["method"].isin(REALM_VARS)].copy()
    ws_add = df_iso_ws.rename(columns={
        "cohort": "donor_id",
        "embed_wall_s": "embed_wall_seconds",
        "cluster_wall_s": "cluster_wall_seconds",
        "embed_peak_rss_mb": "peak_rss_mb",
        "max_cg_rel_res": "max_cg_rel_residual",
    }).copy()
    ws_add["dataset"] = "xenium_human_breast_wholeslide"
    ws_add["slice_id"] = ws_add["donor_id"].str.lower()
    ws_add["n_true_clusters"] = 17
    ws_add["k_abs_error"] = 0
    for col in ws_keep.columns:
        if col not in ws_add.columns:
            ws_add[col] = np.nan
    ws_merged = pd.concat([ws_keep, ws_add[ws_keep.columns]], ignore_index=True)
    ws_merged.to_csv(ws_raw_path, sep="\t", index=False)

    ws_sum_cols = ["macro_f1", "ari", "nmi", "thin_domain_mean_f1", "stavag_boundary_contrast", "stavag_adj_r2", "embed_wall_seconds", "peak_rss_mb"]
    ws_sum = ws_merged.groupby(["donor_id", "clustering_head", "method"], as_index=False)[ws_sum_cols].mean()
    ws_sum.to_csv(ws_dir / "xenium_wholeslide_summary.tsv", sep="\t", index=False)

    p5_full = pd.read_csv(p5_path, sep="\t")
    extra_raws = [p5_full]
    for fn in ("CellCharter_all_raw.tsv", "GraphST_Official_all_raw.tsv", "SEDR_Official_all_raw.tsv", "STAGATE_Official_all_raw.tsv"):
        fp = sp_dir / fn
        if fp.is_file():
            extra_raws.append(pd.read_csv(fp, sep="\t"))
    all_raw = pd.concat(extra_raws, ignore_index=True)
    t2_raw = all_raw[all_raw["tier"].isin(["tier2_heldout_validation", "tier2_ext_her2st"])].copy()
    t2_sl = t2_raw.groupby(["clustering_head", "method", "donor_id", "slice_id"], as_index=False)[["macro_f1", "ari", "nmi", "stavag_adj_r2"]].mean()
    t2_dn = t2_sl.groupby(["clustering_head", "method", "donor_id"], as_index=False)[["macro_f1", "ari", "nmi", "stavag_adj_r2"]].mean()
    rng_b = np.random.default_rng(2026)
    boot_rows = []
    for head in ("leiden_exact_k", "gmm_oracle_k", "kmeans_oracle_k"):
        sub_h = t2_dn[t2_dn["clustering_head"] == head]
        ref_df = sub_h[sub_h["method"] == "CLARIM"].set_index("donor_id")
        for mb in sorted(sub_h["method"].unique()):
            if mb == "CLARIM":
                continue
            b_df = sub_h[sub_h["method"] == mb].set_index("donor_id")
            common = sorted(ref_df.index.intersection(b_df.index))
            if len(common) < 2:
                continue
            idx = rng_b.integers(0, len(common), size=(2000, len(common)))
            for metric in ("macro_f1", "ari", "nmi", "stavag_adj_r2"):
                diff = (ref_df.loc[common, metric].values - b_df.loc[common, metric].values).astype(np.float64)
                means = diff[idx].mean(axis=1)
                boot_rows.append({
                    "subset": "tier2_all10_blind",
                    "head": head,
                    "metric": metric,
                    "method_a": "CLARIM",
                    "method_b": mb,
                    "mean_diff": float(np.mean(diff)),
                    "ci_lo": float(np.quantile(means, 0.025)),
                    "ci_hi": float(np.quantile(means, 0.975)),
                    "n_donors": int(len(common)),
                })
    pd.DataFrame(boot_rows).to_csv(sp_dir / "master_bootstrap_ci.tsv", sep="\t", index=False)

    if (V2 / "thread_scaling.tsv").is_file():
        shutil.copy2(V2 / "thread_scaling.tsv", ws_dir / "realm_thread_scaling.tsv")
    if (V2 / "ann_recall.tsv").is_file():
        shutil.copy2(V2 / "ann_recall.tsv", ws_dir / "realm_ann_recall.tsv")
    print("MERGED_ALL_V2_RESULTS_OK")


if __name__ == "__main__":
    main()
