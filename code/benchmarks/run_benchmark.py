import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import anndata as ad
import leidenalg
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.stats import kruskal
from sklearn.manifold import trustworthiness
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
import umap

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT / "code" / "methods", REPO_ROOT / "code" / "functions"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval.clustering_heads import _build_igraph_from_embedding, cluster_embedding
from eval.metrics import compute_classification_metrics
from eval.stavag_verification import evaluate_stavag_heldout_boundaries
from realm.realm_fast import _load_realm_cpp_lib, run_realm_cpp
from realm.sparse_solver import build_symmetric_knn_affinity


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * m / np.arange(1, m + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def _hungarian_align(y_true_int: np.ndarray, y_pred: np.ndarray, n_true: int) -> np.ndarray:
    pred_u = np.unique(y_pred)
    cost = np.zeros((len(pred_u), n_true), dtype=np.int64)
    for pi, pv in enumerate(pred_u):
        mask = y_pred == pv
        for ti in range(n_true):
            cost[pi, ti] = int(np.sum(mask & (y_true_int == ti)))
    r_ind, c_ind = linear_sum_assignment(-cost)
    mapping: Dict[int, int] = {}
    for ri, ci in zip(r_ind, c_ind):
        mapping[int(pred_u[ri])] = int(ci)
    nxt = n_true
    for pv in pred_u:
        if int(pv) not in mapping:
            mapping[int(pv)] = nxt
            nxt += 1
    return np.array([mapping[int(v)] for v in y_pred], dtype=np.int64)


def _edge_purif_stats(A: sparse.csr_matrix, y_int: np.ndarray, rng: np.random.Generator, n_perm: int = 100) -> Dict[str, float]:
    triu = sparse.triu(A, k=1).tocoo()
    w = np.asarray(triu.data, dtype=np.float64)
    same = (y_int[triu.row] == y_int[triu.col]).astype(np.int8)
    w_in = w[same == 1]
    w_cr = w[same == 0]
    m_in = float(np.mean(w_in)) if len(w_in) > 0 else 0.0
    m_cr = float(np.mean(w_cr)) if len(w_cr) > 0 else 1e-12
    ratio = float(m_in / max(m_cr, 1e-12))
    auc = float(roc_auc_score(same, w)) if (len(w_in) > 0 and len(w_cr) > 0) else 0.5
    null_aucs = np.empty(n_perm, dtype=np.float64)
    for k in range(n_perm):
        yp = rng.permutation(y_int)
        sp = (yp[triu.row] == yp[triu.col]).astype(np.int8)
        null_aucs[k] = float(roc_auc_score(sp, w)) if (np.any(sp == 1) and np.any(sp == 0)) else 0.5
    return {
        "mean_within": m_in,
        "mean_cross": m_cr,
        "ratio": ratio,
        "auroc": auc,
        "null_auroc_mean": float(np.mean(null_aucs)),
        "null_auroc_p95": float(np.quantile(null_aucs, 0.95)),
    }


def _knn_preservation(X_ref: np.ndarray, Z_emb: np.ndarray, k: int = 15) -> float:
    n = X_ref.shape[0]
    k_eff = min(k, n - 1)
    nn1 = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean").fit(X_ref)
    nn2 = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean").fit(Z_emb)
    i1 = nn1.kneighbors(X_ref, return_distance=False)[:, 1:]
    i2 = nn2.kneighbors(Z_emb, return_distance=False)[:, 1:]
    return float(np.mean([len(set(i1[i]).intersection(i2[i])) / float(k_eff) for i in range(n)]))


def _run_variant(
    variant: str,
    X: np.ndarray,
    coords: Optional[np.ndarray],
    seed: int,
    n_jobs: int = 4,
    return_edge_history: bool = False,
) -> Dict[str, object]:
    is_sp = coords is not None
    om = 0.6 if is_sp else 0.0
    if variant == "CLARIM":
        return run_realm_cpp(X, coords, omega=om, seed=seed, n_jobs=n_jobs, return_edge_history=return_edge_history)
    if variant == "CLARIM-EdgeBasis":
        return run_realm_cpp(X, coords, omega=om, seed=seed, n_jobs=n_jobs, update_edges=True, update_basis=True, use_macro=False, return_edge_history=return_edge_history)
    if variant == "CLARIM-Edge":
        return run_realm_cpp(X, coords, omega=om, seed=seed, n_jobs=n_jobs, update_edges=True, update_basis=False, use_macro=False, return_edge_history=return_edge_history)
    if variant == "CLARIM-Macro":
        return run_realm_cpp(X, coords, omega=om, seed=seed, n_jobs=n_jobs, update_edges=False, update_basis=True, use_macro=True, return_edge_history=return_edge_history)
    if variant == "CLARIM-Open":
        return run_realm_cpp(X, coords, omega=om, seed=seed, n_jobs=n_jobs, update_edges=False, update_basis=False, use_macro=False, return_edge_history=return_edge_history)
    if variant == "CLARIM-Raw":
        return run_realm_cpp(X, coords, omega=om, seed=seed, n_jobs=n_jobs, tilde_eta_e=1.5, tilde_eta_s=3.0, macro_resolution=1.5, return_edge_history=return_edge_history)
    raise ValueError(f"Unknown variant: {variant}")


def _eval_spatial_slice(job: Tuple[str, str, str, str, Tuple[str, ...], Tuple[int, ...], bool]) -> Tuple[str, List[Dict[str, object]], List[Dict[str, object]]]:
    os.environ["OMP_NUM_THREADS"] = "4"
    tier, dataset, donor_id, h5_str, variants, seeds, do_sweep = job
    h5p = Path(h5_str)
    adata = ad.read_h5ad(h5p)
    slice_id = h5p.stem
    hv = np.asarray(adata.var["highly_variable"].values, dtype=bool)
    X_sub = adata.X[:, hv]
    X = X_sub.toarray().astype(np.float64) if sparse.issparse(X_sub) else np.asarray(X_sub, dtype=np.float64)
    has_st = "stavag_heldout" in adata.var.columns
    if has_st:
        st_mask = np.asarray(adata.var["stavag_heldout"].values, dtype=bool)
        X_st_sub = adata.X[:, st_mask]
        X_st = X_st_sub.toarray().astype(np.float64) if sparse.issparse(X_st_sub) else np.asarray(X_st_sub, dtype=np.float64)
    else:
        X_st = None
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    y_true = np.asarray(adata.obs["domain"].astype(str).values)
    n_true = int(len(np.unique(y_true)))
    ref_adj = build_symmetric_knn_affinity(coords, k=6)
    heads = ("leiden_exact_k", "gmm_oracle_k", "kmeans_oracle_k", "leiden_estimated_k")
    if tier == "tier1_dev":
        heads = ("leiden_exact_k", "leiden_matched_k", "gmm_oracle_k", "kmeans_oracle_k", "leiden_estimated_k")

    rows: List[Dict[str, object]] = []
    sweep_rows: List[Dict[str, object]] = []
    for var in variants:
        for seed in seeds:
            res = _run_variant(var, X, coords, seed=seed, n_jobs=4)
            Z = res["Z"]
            wsec = float(res["wall_seconds"])
            for hmode in heads:
                t_c0 = time.perf_counter()
                yp, hmeta = cluster_embedding(Z, mode=hmode, n_clusters=n_true if hmode != "leiden_estimated_k" else None, seed=seed)
                csec = float(time.perf_counter() - t_c0)
                k_found = int(hmeta["n_clusters_found"])
                if hmode in ("leiden_exact_k", "gmm_oracle_k", "kmeans_oracle_k"):
                    assert k_found == n_true
                cm = compute_classification_metrics(y_true, yp, thin_fraction_threshold=0.12)
                sm = evaluate_stavag_heldout_boundaries(X_st, yp, ref_adj) if X_st is not None else {
                    "stavag_boundary_contrast": float("nan"), "stavag_adj_r2": float("nan"),
                }
                rows.append({
                    "tier": tier,
                    "dataset": dataset,
                    "donor_id": donor_id,
                    "slice_id": slice_id,
                    "n_obs": int(adata.n_obs),
                    "n_true_clusters": n_true,
                    "method": var,
                    "seed": seed,
                    "clustering_head": hmode,
                    "post_action": str(hmeta.get("post_action", "none")),
                    "n_pred_clusters": k_found,
                    "k_abs_error": abs(k_found - n_true),
                    "macro_f1": float(cm["macro_f1"]),
                    "micro_f1": float(cm["micro_f1"]),
                    "balanced_accuracy": float(cm["balanced_accuracy"]),
                    "ari": float(cm["ari"]),
                    "ami": float(cm["ami"]),
                    "nmi": float(cm["nmi"]),
                    "thin_domain_mean_f1": float(cm["thin_domain_mean_f1"]),
                    "stavag_boundary_contrast": float(sm["stavag_boundary_contrast"]),
                    "stavag_adj_r2": float(sm["stavag_adj_r2"]),
                    "embed_wall_seconds": wsec,
                    "cluster_wall_seconds": csec,
                    "energy_monotone": bool(res["energy_monotone"]),
                    "n_components_init": int(res["n_components_init"]),
                    "n_components_final": int(res["n_components_final"]),
                    "max_cg_rel_residual": float(res["max_cg_rel_residual"]),
                    "cg_converged": bool(res["cg_converged"]),
                    "edge_accept_rate": float(res["edge_accept_rate"]),
                    "p_accept_rate": float(res["p_accept_rate"]),
                    "global_rejects": int(res["global_rejects"]),
                    "k_macro": int(res["k_macro"]),
                    "mean_rank": float(res["mean_rank"]),
                })
            if do_sweep and seed == seeds[0] and var in ("CLARIM", "CLARIM-Raw", "CLARIM-Open", "CLARIM-Macro"):
                g_emb = _build_igraph_from_embedding(Z, n_neighbors=15)
                mlbl = {"CLARIM": "A4_Calibrated", "CLARIM-Raw": "A4_FullClosedLoop", "CLARIM-Open": "A0_OpenLoop", "CLARIM-Macro": "A2_MacroOnly"}[var]
                for r_val in (0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.6, 2.0):
                    part = leidenalg.find_partition(g_emb, leidenalg.RBConfigurationVertexPartition, weights="weight", resolution_parameter=float(r_val), seed=int(seed))
                    yp = np.asarray(part.membership, dtype=np.int64)
                    cm = compute_classification_metrics(y_true, yp, thin_fraction_threshold=0.12)
                    sweep_rows.append({
                        "tier": tier,
                        "dataset": dataset,
                        "donor_id": donor_id,
                        "slice_id": slice_id,
                        "method": mlbl,
                        "resolution": float(r_val),
                        "n_true_domains": n_true,
                        "n_pred_clusters": int(cm["n_pred_clusters"]),
                        "macro_f1": float(cm["macro_f1"]),
                        "ari": float(cm["ari"]),
                        "nmi": float(cm["nmi"]),
                    })
    print(f"DONE_SP {dataset} {slice_id}", flush=True)
    return slice_id, rows, sweep_rows


def main() -> None:
    data_root = Path(os.environ.get("REALM_DATA_ROOT", "data"))
    proc = data_root / "processed"
    out_dir = Path(os.environ.get("REALM_OUT_DIR", "results/benchmark_runs"))
    out_dir.mkdir(parents=True, exist_ok=True)

    slices: List[Tuple[str, str, str, Path, bool]] = []
    slices.append(("tier1_dev", "hbrc1_visium", "HBRC1", proc / "tier1_dev" / "hbrc1_visium_blockA_sec1.h5ad", False))
    for p in sorted((proc / "tier1_dev").glob("maynard_dlpfc_*.h5ad")):
        slices.append(("tier1_dev", "maynard_dlpfc", "Br5292", p, False))
    for p in sorted((proc / "tier2_heldout_validation").glob("maynard_dlpfc_*.h5ad")):
        donor = "Br5595" if int(p.stem.split("_")[-1]) <= 151672 else "Br8100"
        slices.append(("tier2_heldout_validation", "maynard_dlpfc", donor, p, True))
    for p in sorted((proc / "tier2_ext_her2st").glob("her2st_*.h5ad")):
        slices.append(("tier2_ext_her2st", "her2st", p.stem.replace("her2st_", ""), p, False))
    slices.append(("tier3_ext_xenium_breast", "xenium_breast_roi", "Xenium_Rep1", proc / "tier3_ext_xenium_breast" / "xenium_rep1_tumor_roi.h5ad", False))
    slices.append(("tier3_ext_xenium_breast", "xenium_breast_roi", "Xenium_Rep2", proc / "tier3_ext_xenium_breast" / "xenium_rep2_tumor_roi.h5ad", False))
    slices.append(("tier3_ext_crossplatform", "starmap_cortex", "STARmap_BY3", proc / "tier3_ext_crossplatform" / "starmap_mouse_visual_cortex_by3.h5ad", False))
    slices.append(("tier3_ext_new_cohorts", "mouse_brain_ant1", "Mouse_Brain_Ant1", proc / "tier3_ext_new_cohorts" / "mouse_brain_ant1.h5ad", False))
    slices.append(("tier3_ext_new_cohorts", "melanoma_thrane", "Melanoma_Thrane", proc / "tier3_ext_new_cohorts" / "melanoma_thrane.h5ad", False))
    for p in sorted((proc / "tier3_locked_test_and_controls").glob("synthetic_syn_clean_*.h5ad")):
        slices.append(("tier3_controls", "synthetic_control", p.stem, p, False))

    variants = ("CLARIM", "CLARIM-EdgeBasis", "CLARIM-Edge", "CLARIM-Macro", "CLARIM-Open", "CLARIM-Raw")
    seeds = (11, 19, 29, 41, 53)
    jobs = [(t, d, dn, str(p), variants, seeds, sw) for t, d, dn, p, sw in slices]

    _load_realm_cpp_lib()
    sp_rows: List[Dict[str, object]] = []
    sw_rows: List[Dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        for _, r_loc, s_loc in pool.map(_eval_spatial_slice, jobs):
            sp_rows.extend(r_loc)
            sw_rows.extend(s_loc)

    df_sp = pd.DataFrame(sp_rows)
    df_sp.to_csv(out_dir / "spatial_all_raw.tsv", sep="\t", index=False)
    pd.DataFrame(sw_rows).to_csv(out_dir / "dlpfc_leiden_sweep.tsv", sep="\t", index=False)
    print(f"SAVED_SPATIAL rows={len(df_sp)} mono={df_sp['energy_monotone'].mean():.4f} cg_ok={df_sp['cg_converged'].mean():.4f}", flush=True)

    sc_specs = [
        ("paul15_scrna", proc / "tier3_locked_test_and_controls" / "paul15_scrna_secondary.h5ad"),
        ("pbmc3k_scrna", proc / "tier3_locked_test_and_controls" / "pbmc3k_scrna_human.h5ad"),
    ]
    sc_rows: List[Dict[str, object]] = []
    sc_geom: List[Dict[str, object]] = []
    sc_umaps: Dict[str, np.ndarray] = {}
    sc_meta: Dict[str, object] = {}
    for sc_tag, h5p in sc_specs:
        adata_sc = ad.read_h5ad(h5p)
        hv = np.asarray(adata_sc.var["highly_variable"].values, dtype=bool)
        X_sub = adata_sc.X[:, hv]
        X_sc = X_sub.toarray().astype(np.float64) if sparse.issparse(X_sub) else np.asarray(X_sub, dtype=np.float64)
        y_sc = np.asarray(adata_sc.obs["domain"].astype(str).values)
        doms = sorted(np.unique(y_sc).tolist())
        dmap = {d: i for i, d in enumerate(doms)}
        y_int = np.array([dmap[d] for d in y_sc], dtype=np.int64)
        n_sc = len(doms)
        sc_umaps[f"{sc_tag.split('_')[0]}__y_true"] = y_int
        sc_meta[f"{sc_tag.split('_')[0]}__domains"] = doms
        for var in variants:
            med_pick = []
            for seed in seeds:
                res = _run_variant(var, X_sc, None, seed=seed, n_jobs=8)
                Z = res["Z"]
                tw = float(trustworthiness(X_sc, Z, n_neighbors=15))
                kp = _knn_preservation(X_sc, Z, k=15)
                sc_geom.append({"dataset": sc_tag, "method": var, "seed": seed, "trustworthiness_15": tw, "knn_preservation_15": kp, "embed_wall_seconds": float(res["wall_seconds"])})
                for hmode in ("leiden_exact_k", "gmm_oracle_k", "kmeans_oracle_k", "leiden_estimated_k"):
                    yp, hmeta = cluster_embedding(Z, mode=hmode, n_clusters=n_sc if hmode != "leiden_estimated_k" else None, seed=seed)
                    cm = compute_classification_metrics(y_sc, yp, thin_fraction_threshold=0.12)
                    sc_rows.append({
                        "dataset": sc_tag,
                        "method": var,
                        "seed": seed,
                        "clustering_head": hmode,
                        "post_action": str(hmeta.get("post_action", "none")),
                        "n_pred_clusters": int(hmeta["n_clusters_found"]),
                        "k_abs_error": abs(int(hmeta["n_clusters_found"]) - n_sc),
                        "macro_f1": float(cm["macro_f1"]),
                        "micro_f1": float(cm["micro_f1"]),
                        "balanced_accuracy": float(cm["balanced_accuracy"]),
                        "ari": float(cm["ari"]),
                        "ami": float(cm["ami"]),
                        "nmi": float(cm["nmi"]),
                        "embed_wall_seconds": float(res["wall_seconds"]),
                        "energy_monotone": bool(res["energy_monotone"]),
                    })
                    pick_head = "leiden_exact_k" if sc_tag == "paul15_scrna" else "leiden_estimated_k"
                    if hmode == pick_head and var in ("CLARIM", "CLARIM-Open"):
                        med_pick.append((float(cm["ari"]), seed, Z))
            if var in ("CLARIM", "CLARIM-Open") and med_pick:
                med_pick.sort(key=lambda x: x[0])
                m_ari, m_seed, m_Z = med_pick[len(med_pick) // 2]
                um = umap.UMAP(n_neighbors=15, min_dist=0.3, random_state=m_seed).fit_transform(m_Z)
                pfx = sc_tag.split("_")[0]
                sc_umaps[f"{pfx}__{var}__umap"] = um.astype(np.float32)
                sc_umaps[f"{pfx}__{var}__med_seed"] = np.array([m_seed], dtype=np.int64)
                sc_umaps[f"{pfx}__{var}__med_ari"] = np.array([m_ari], dtype=np.float64)

    pd.DataFrame(sc_rows).to_csv(out_dir / "scrna_all_raw.tsv", sep="\t", index=False)
    pd.DataFrame(sc_geom).to_csv(out_dir / "scrna_geom.tsv", sep="\t", index=False)
    np.savez_compressed(out_dir / "scrna_umaps.npz", **sc_umaps)
    (out_dir / "scrna_meta.json").write_text(json.dumps(sc_meta, indent=2))
    print("SAVED_SCRNA", flush=True)

    bio_specs = [
        ("HBRC1", proc / "tier1_dev" / "hbrc1_visium_blockA_sec1.h5ad", "leiden_exact_k", ["ERBB2", "EPCAM", "ESR1", "KRT8", "MUC1", "FASN", "CD74", "IGHG1", "PTPRC", "COL1A1"]),
        ("HER2_H1", proc / "tier2_ext_her2st" / "her2st_H1.h5ad", "leiden_exact_k", ["ERBB2", "ESR1", "KRT8", "KRT18", "KRT19", "MUC1", "FASN", "CD74", "IGHG1", "CD3D", "COL1A1", "FABP4"]),
        ("DLPFC_151673", proc / "tier2_heldout_validation" / "maynard_dlpfc_151673.h5ad", "gmm_oracle_k", ["MOBP", "MBP", "SNAP25", "PCP4", "HPCAL1", "CCK", "RORB", "AQP4"]),
        ("STARmap_BY3", proc / "tier3_ext_crossplatform" / "starmap_mouse_visual_cortex_by3.h5ad", "leiden_exact_k", []),
    ]
    rng = np.random.default_rng(2026)
    purif_rows: List[Dict[str, object]] = []
    kw_rows: List[Dict[str, object]] = []
    dot_rows: List[Dict[str, object]] = []
    bio_npz: Dict[str, np.ndarray] = {}
    bio_meta: Dict[str, object] = {}

    for tag, h5p, hmode, markers in bio_specs:
        adata = ad.read_h5ad(h5p)
        hv = np.asarray(adata.var["highly_variable"].values, dtype=bool)
        X_sub = adata.X[:, hv]
        X = X_sub.toarray().astype(np.float64) if sparse.issparse(X_sub) else np.asarray(X_sub, dtype=np.float64)
        coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
        y_str = np.asarray(adata.obs["domain"].astype(str).values)
        dom_names = sorted(np.unique(y_str).tolist())
        dmap = {d: i for i, d in enumerate(dom_names)}
        y_int = np.array([dmap[d] for d in y_str], dtype=np.int64)
        n_true = len(dom_names)
        bio_npz[f"{tag}__coords"] = coords
        bio_npz[f"{tag}__y_true"] = y_int
        bio_meta[f"{tag}__domains"] = dom_names
        bio_meta[f"{tag}__metrics"] = {}

        for mname in ("CLARIM-Open", "CLARIM-EdgeBasis", "CLARIM"):
            sub_df = df_sp[(df_sp["slice_id"] == h5p.stem) & (df_sp["method"] == mname) & (df_sp["clustering_head"] == hmode)].sort_values("macro_f1")
            med_row = sub_df.iloc[len(sub_df) // 2]
            med_seed = int(med_row["seed"])
            need_hist = (mname in ("CLARIM", "CLARIM-EdgeBasis") and tag in ("HBRC1", "HER2_H1", "STARmap_BY3"))
            res = _run_variant(mname, X, coords, seed=med_seed, n_jobs=8, return_edge_history=need_hist)
            yp_raw, _ = cluster_embedding(res["Z"], mode=hmode, n_clusters=n_true, seed=med_seed)
            yp_al = _hungarian_align(y_int, yp_raw, n_true)
            bio_npz[f"{tag}__{mname}__pred"] = yp_al
            bio_meta[f"{tag}__metrics"][mname] = {
                "med_seed": med_seed,
                "med_macro_f1": float(med_row["macro_f1"]),
                "med_ari": float(med_row["ari"]),
                "mean_macro_f1": float(sub_df["macro_f1"].mean()),
                "sd_macro_f1": float(sub_df["macro_f1"].std(ddof=1)),
                "mean_ari": float(sub_df["ari"].mean()),
                "sd_ari": float(sub_df["ari"].std(ddof=1)),
                "mean_nmi": float(sub_df["nmi"].mean()),
                "sd_nmi": float(sub_df["nmi"].std(ddof=1)),
            }
            if need_hist:
                e0 = float(res["trajectory"][0]["energy"])
                for t_idx in range(len(res["trajectory"])):
                    st_s = _edge_purif_stats(res["A_s_history"][t_idx], y_int, rng, n_perm=100)
                    st_e = _edge_purif_stats(res["A_e_history"][t_idx], y_int, rng, n_perm=100)
                    purif_rows.append({
                        "dataset": tag,
                        "method": mname,
                        "iter": int(t_idx),
                        "energy": float(res["trajectory"][t_idx]["energy"]),
                        "rel_energy": float(res["trajectory"][t_idx]["energy"] / max(abs(e0), 1e-12)),
                        "spat_ratio": st_s["ratio"],
                        "spat_auroc": st_s["auroc"],
                        "spat_null_p95": st_s["null_auroc_p95"],
                        "expr_ratio": st_e["ratio"],
                        "expr_auroc": st_e["auroc"],
                        "expr_null_p95": st_e["null_auroc_p95"],
                    })
                if tag == "HBRC1" and mname == "CLARIM":
                    for lbl, Amat in [("As0", res["A_s_history"][0]), ("AsF", res["A_s_history"][-1]), ("Ae0", res["A_e_history"][0]), ("AeF", res["A_e_history"][-1])]:
                        triu = sparse.triu(Amat, k=1).tocoo()
                        bio_npz[f"HBRC1__{lbl}_w"] = np.asarray(triu.data, dtype=np.float32)
                        bio_npz[f"HBRC1__{lbl}_same"] = (y_int[triu.row] == y_int[triu.col]).astype(np.int8)

            if markers:
                present = [g for g in markers if g in adata.var_names]
                pvals = []
                tmp_kw = []
                for g in present:
                    vx = adata[:, g].X
                    v = vx.toarray().ravel() if sparse.issparse(vx) else np.asarray(vx).ravel()
                    groups = [v[yp_al == ci] for ci in range(n_true) if np.sum(yp_al == ci) >= 2]
                    h_stat, p_val = kruskal(*groups) if (len(groups) >= 2 and np.std(v) > 1e-12) else (0.0, 1.0)
                    pvals.append(float(p_val))
                    tmp_kw.append({
                        "dataset": tag,
                        "method": mname,
                        "gene": g,
                        "is_hvg": bool(adata.var.loc[g, "highly_variable"]),
                        "is_stavag_heldout": bool(adata.var.loc[g, "stavag_heldout"]),
                        "kruskal_H": float(h_stat),
                        "p_value": float(p_val),
                    })
                qs = _bh_fdr(np.array(pvals))
                for rec, qv in zip(tmp_kw, qs):
                    rec["fdr_q"] = float(qv)
                    kw_rows.append(rec)
                if mname == "CLARIM":
                    for g in present:
                        vx = adata[:, g].X
                        v = vx.toarray().ravel() if sparse.issparse(vx) else np.asarray(vx).ravel()
                        vz = (v - np.mean(v)) / (np.std(v) + 1e-12)
                        for ci, cname in enumerate(dom_names):
                            m = yp_al == ci
                            dot_rows.append({
                                "dataset": tag,
                                "gene": g,
                                "is_stavag_heldout": bool(adata.var.loc[g, "stavag_heldout"]),
                                "domain_idx": ci,
                                "domain_name": cname,
                                "mean_z": float(np.mean(vz[m])) if np.any(m) else 0.0,
                                "frac_pos": float(np.mean(v[m] > 0.0)) if np.any(m) else 0.0,
                            })
                    if tag == "HBRC1":
                        for mg in ("ERBB2", "CD74", "FASN"):
                            if mg in adata.var_names:
                                vx = adata[:, mg].X
                                bio_npz[f"HBRC1__marker_{mg}"] = (vx.toarray().ravel() if sparse.issparse(vx) else np.asarray(vx).ravel()).astype(np.float32)

    pd.DataFrame(purif_rows).to_csv(out_dir / "edge_purif.tsv", sep="\t", index=False)
    pd.DataFrame(kw_rows).to_csv(out_dir / "marker_kruskal.tsv", sep="\t", index=False)
    pd.DataFrame(dot_rows).to_csv(out_dir / "marker_dotplot.tsv", sep="\t", index=False)
    np.savez_compressed(out_dir / "bio_viz_bundle.npz", **bio_npz)
    (out_dir / "bio_viz_meta.json").write_text(json.dumps(bio_meta, indent=2))
    print("ALL_SPATIAL_SCRNA_BIO_DONE", flush=True)


if __name__ == "__main__":
    main()
