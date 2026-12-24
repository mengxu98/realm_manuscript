from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.stats import kruskal
from sklearn.manifold import trustworthiness
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
import umap
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.adaptive_graph import run_adaptive_spectral_clr, run_denoise_regraph_2step
from baselines.classical_manifold import (
    run_diffusion_maps,
    run_laplacian_eigenmaps,
    run_pca_baseline,
    run_spectral_clustering_embedding,
)
from baselines.spatial_linear import run_banksy, run_graphpca
from eval.clustering_heads import cluster_embedding
from eval.metrics import compute_classification_metrics
from eval.stavag_verification import evaluate_stavag_heldout_boundaries
from realm.iterative_manifold import run_clarim, run_iterative_manifold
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


def _edge_purif_stats(A: sparse.csr_matrix, y_int: np.ndarray, rng: np.random.Generator, n_perm: int = 200) -> Dict[str, float]:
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
        if np.any(sp == 1) and np.any(sp == 0):
            null_aucs[k] = float(roc_auc_score(sp, w))
        else:
            null_aucs[k] = 0.5
    return {
        "mean_within": m_in,
        "mean_cross": m_cr,
        "ratio": ratio,
        "auroc": auc,
        "null_auroc_mean": float(np.mean(null_aucs)),
        "null_auroc_p95": float(np.quantile(null_aucs, 0.95)),
        "perm_p": float((1 + np.sum(null_aucs >= auc)) / (n_perm + 1)),
    }


def _knn_preservation(X_ref: np.ndarray, Z_emb: np.ndarray, k: int = 15) -> float:
    n = X_ref.shape[0]
    k_eff = min(k, n - 1)
    nn1 = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean").fit(X_ref)
    nn2 = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean").fit(Z_emb)
    i1 = nn1.kneighbors(X_ref, return_distance=False)[:, 1:]
    i2 = nn2.kneighbors(Z_emb, return_distance=False)[:, 1:]
    overlaps = [len(set(i1[i]).intersection(i2[i])) / float(k_eff) for i in range(n)]
    return float(np.mean(overlaps))


def _run_spatial_cpu(method: str, X: np.ndarray, coords: np.ndarray, p2_params: Dict[str, object], cal_params: Dict[str, object], seed: int, return_edge_history: bool = False) -> Dict[str, object]:
    if method == "CLARIM":
        return run_clarim(X, coords, variant="CLARIM", compute_commutator=False, seed=seed, return_edge_history=return_edge_history, **{k: v for k, v in cal_params.items() if k not in ("tilde_eta_s", "tilde_eta_e", "macro_resolution")}, tilde_eta_s=float(cal_params["tilde_eta_s"]), tilde_eta_e=float(cal_params["tilde_eta_e"]), macro_resolution=float(cal_params["macro_resolution"]))
    if method == "CLARIM-EdgeBasis":
        return run_clarim(X, coords, variant="CLARIM-EdgeBasis", compute_commutator=False, seed=seed, return_edge_history=return_edge_history, **{k: v for k, v in cal_params.items() if k not in ("tilde_eta_s", "tilde_eta_e", "macro_resolution")}, tilde_eta_s=float(cal_params["tilde_eta_s"]), tilde_eta_e=float(cal_params["tilde_eta_e"]), macro_resolution=float(cal_params["macro_resolution"]))
    if method == "CLARIM-Edge":
        return run_clarim(X, coords, variant="CLARIM-Edge", compute_commutator=False, seed=seed, return_edge_history=return_edge_history, **{k: v for k, v in cal_params.items() if k not in ("tilde_eta_s", "tilde_eta_e", "macro_resolution")}, tilde_eta_s=float(cal_params["tilde_eta_s"]), tilde_eta_e=float(cal_params["tilde_eta_e"]), macro_resolution=float(cal_params["macro_resolution"]))
    if method == "CLARIM-Raw":
        return run_iterative_manifold(X, coords, variant="A4_FullClosedLoop", compute_commutator=False, seed=seed, **p2_params)
    if method == "CLARIM-Macro":
        return run_iterative_manifold(X, coords, variant="A2_MacroOnly", compute_commutator=False, seed=seed, **cal_params)
    if method == "CLARIM-Open":
        return run_iterative_manifold(X, coords, variant="A0_OpenLoop", compute_commutator=False, seed=seed, **cal_params)
    if method == "GraphPCA":
        return run_graphpca(X, coords, lam=2.0, k_spat=6, d=20, seed=seed)
    if method == "BANKSY":
        return run_banksy(X, coords, lam_m=0.8, k_geom=15, d=20, seed=seed)
    if method == "Spectral_Coupled":
        return run_spectral_clustering_embedding(X, coords, k_spat=6, k_expr=15, omega=0.6, d=20, seed=seed)
    if method == "DenoiseRegraph_2Step":
        return run_denoise_regraph_2step(X, coords, k_spat=6, k_expr=15, omega=0.6, d=20, seed=seed)
    if method == "AdaptiveSpectral_CLR":
        return run_adaptive_spectral_clr(X, coords, k_spat=6, k_expr=15, omega=0.6, d=20, seed=seed)
    raise ValueError(f"Unknown spatial method: {method}")


def _run_scrna_cpu(method: str, X: np.ndarray, p2_params: Dict[str, object], cal_params: Dict[str, object], seed: int) -> Dict[str, object]:
    p_sc = dict(cal_params)
    p_sc["omega"] = 0.0
    p2_sc = dict(p2_params)
    p2_sc["omega"] = 0.0
    if method == "CLARIM":
        return run_iterative_manifold(X, None, variant="A4_FullClosedLoop", compute_commutator=False, seed=seed, **p_sc)
    if method == "CLARIM-EdgeBasis":
        return run_iterative_manifold(X, None, variant="A1_EdgeBasis", compute_commutator=False, seed=seed, **p_sc)
    if method == "CLARIM-Edge":
        return run_iterative_manifold(X, None, variant="A1_EdgeOnly", compute_commutator=False, seed=seed, **p_sc)
    if method == "CLARIM-Raw":
        return run_iterative_manifold(X, None, variant="A4_FullClosedLoop", compute_commutator=False, seed=seed, **p2_sc)
    if method == "CLARIM-Macro":
        return run_iterative_manifold(X, None, variant="A2_MacroOnly", compute_commutator=False, seed=seed, **p_sc)
    if method == "CLARIM-Open":
        return run_iterative_manifold(X, None, variant="A0_OpenLoop", compute_commutator=False, seed=seed, **p_sc)
    if method == "PCA":
        return run_pca_baseline(X, d=20, seed=seed)
    if method == "DiffMap_Expr":
        return run_diffusion_maps(X, None, k_expr=15, omega=0.0, d=20, seed=seed)
    if method == "LapEigen_Expr":
        return run_laplacian_eigenmaps(X, None, coupled=False, k_expr=15, omega=0.0, d=20, seed=seed)
    raise ValueError(f"Unknown scRNA method: {method}")


def _eval_one_spatial_slice(job: Tuple[str, str, str, str, Dict[str, object], Dict[str, object], float, List[str], List[int], Tuple[str, ...]]) -> Tuple[str, float, List[Dict[str, object]]]:
    tier, dataset, donor_id, h5p_str, p2_params, cal_params, thin_thr, spatial_methods, seeds, heads = job
    h5p = Path(h5p_str)
    adata = ad.read_h5ad(h5p)
    slice_id = h5p.stem
    hv = np.asarray(adata.var["highly_variable"].values, dtype=bool)
    st_mask = np.asarray(adata.var["stavag_heldout"].values, dtype=bool)
    assert not np.any(hv & st_mask)
    X_sub = adata.X[:, hv]
    X = X_sub.toarray().astype(np.float64) if sparse.issparse(X_sub) else np.asarray(X_sub, dtype=np.float64)
    X_st_sub = adata.X[:, st_mask]
    X_st = X_st_sub.toarray().astype(np.float64) if sparse.issparse(X_st_sub) else np.asarray(X_st_sub, dtype=np.float64)
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    y_true = np.asarray(adata.obs["domain"].astype(str).values)
    n_true = int(len(np.unique(y_true)))
    ref_adj = build_symmetric_knn_affinity(coords, k=6)
    t_slice0 = time.perf_counter()
    local_rows: List[Dict[str, object]] = []

    for method in spatial_methods:
        for seed in seeds:
            res = _run_spatial_cpu(method, X, coords, p2_params, cal_params, seed=seed)
            Z = res["Z"]
            wsec = float(res["wall_seconds"])
            for hmode in heads:
                y_pred, hmeta = cluster_embedding(Z, mode=hmode, n_clusters=n_true, seed=seed)
                k_found = int(hmeta["n_clusters_found"])
                if hmode in ("leiden_exact_k", "gmm_oracle_k", "kmeans_oracle_k"):
                    assert k_found == n_true, f"k mismatch {method} {slice_id} {hmode}: {k_found} != {n_true}"
                cm = compute_classification_metrics(y_true, y_pred, thin_fraction_threshold=thin_thr)
                sm = evaluate_stavag_heldout_boundaries(X_st, y_pred, ref_adj)
                local_rows.append({
                    "tier": tier,
                    "dataset": dataset,
                    "donor_id": donor_id,
                    "slice_id": slice_id,
                    "n_obs": int(adata.n_obs),
                    "n_true_clusters": n_true,
                    "method": method,
                    "seed": seed,
                    "clustering_head": hmode,
                    "n_pred_clusters": k_found,
                    "k_abs_error": abs(k_found - n_true),
                    "post_action": str(hmeta.get("post_action", "none")),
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
                    "energy_monotone": bool(res.get("energy_monotone", True)),
                    "n_components_final": int(res.get("n_components_final", 1)),
                })
    return slice_id, float(time.perf_counter() - t_slice0), local_rows


def main() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "data" / "configs" / "benchmark_protocol.yaml").read_text())
    p2_params = dict(yaml.safe_load((REPO_ROOT / "data" / "configs" / "frozen_phase2_params.yaml").read_text())["parameters"])
    cal_params = dict(yaml.safe_load((REPO_ROOT / "data" / "configs" / "frozen_phase35_calibrated.yaml").read_text())["parameters"])
    thin_thr = float(cfg["metrics"]["thin_domain_fraction_threshold"])
    mcr2_eps2 = float(cfg["metrics"]["mcr2_eps2"])

    data_root = Path(os.environ.get("REALM_DATA_ROOT", "data"))
    proc = data_root / "processed"
    out_dir = data_root / "runs" / "phase5_p0"
    out_dir.mkdir(parents=True, exist_ok=True)

    spatial_slices: List[Tuple[str, str, str, Path]] = []
    m_main = pd.read_csv(REPO_ROOT / "data" / "manifests" / "dataset_summary.tsv", sep="\t")
    for _, r in m_main.iterrows():
        if str(r["dataset"]) in ("hbrc1_visium", "maynard_dlpfc"):
            spatial_slices.append((str(r["tier"]), str(r["dataset"]), str(r["donor_id"]), Path(str(r["path"]))))
    m_her2 = pd.read_csv(REPO_ROOT / "data" / "manifests" / "tier2_ext_her2st_summary.tsv", sep="\t")
    for _, r in m_her2.iterrows():
        spatial_slices.append((str(r["tier"]), str(r["dataset"]), str(r["donor_id"]), Path(str(r["path"]))))
    m_st = pd.read_csv(REPO_ROOT / "data" / "manifests" / "tier3_ext_starmap_manifest.tsv", sep="\t")
    for _, r in m_st.iterrows():
        spatial_slices.append((str(r["tier"]), str(r["dataset"]), str(r["donor_id"]), Path(str(r["path"]))))

    spatial_methods = [
        "CLARIM",
        "CLARIM-EdgeBasis",
        "CLARIM-Edge",
        "CLARIM-Raw",
        "CLARIM-Macro",
        "CLARIM-Open",
        "GraphPCA",
        "BANKSY",
        "Spectral_Coupled",
        "DenoiseRegraph_2Step",
        "AdaptiveSpectral_CLR",
    ]
    seeds = [11, 19, 29, 41, 53]
    heads = ("leiden_exact_k", "gmm_oracle_k", "kmeans_oracle_k", "leiden_estimated_k")

    jobs = [
        (tier, dataset, donor_id, str(h5p), p2_params, cal_params, thin_thr, spatial_methods, seeds, heads)
        for tier, dataset, donor_id, h5p in spatial_slices
    ]
    rows: List[Dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=10) as ex:
        for slice_id, sec, local_rows in ex.map(_eval_one_spatial_slice, jobs):
            rows.extend(local_rows)
            print(f"DONE_SPATIAL {slice_id} rows={len(local_rows)} sec={sec:.1f}", flush=True)

    df_sp = pd.DataFrame(rows)
    df_sp.to_csv(out_dir / "phase5_p0_spatial_cpu_raw.tsv", sep="\t", index=False)

    adata_sc = ad.read_h5ad(proc / "tier3_locked_test_and_controls" / "paul15_scrna_secondary.h5ad")
    hv_sc = np.asarray(adata_sc.var["highly_variable"].values, dtype=bool)
    X_sc_sub = adata_sc.X[:, hv_sc]
    X_sc = X_sc_sub.toarray().astype(np.float64) if sparse.issparse(X_sc_sub) else np.asarray(X_sc_sub, dtype=np.float64)
    y_sc = np.asarray(adata_sc.obs["domain"].astype(str).values)
    n_sc = int(len(np.unique(y_sc)))
    sc_methods = ["CLARIM", "CLARIM-EdgeBasis", "CLARIM-Edge", "CLARIM-Raw", "CLARIM-Macro", "CLARIM-Open", "PCA", "DiffMap_Expr", "LapEigen_Expr"]
    sc_rows: List[Dict[str, object]] = []
    geom_rows: List[Dict[str, object]] = []
    sc_doms = sorted(np.unique(y_sc).tolist())
    sc_map = {d: i for i, d in enumerate(sc_doms)}
    y_sc_int = np.array([sc_map[d] for d in y_sc], dtype=np.int64)
    sc_umaps: Dict[str, np.ndarray] = {}

    for method in sc_methods:
        aris_by_seed: List[Tuple[float, int, np.ndarray]] = []
        for seed in seeds:
            res = _run_scrna_cpu(method, X_sc, p2_params, cal_params, seed=seed)
            Z = res["Z"]
            wsec = float(res["wall_seconds"])
            tw = float(trustworthiness(X_sc, Z, n_neighbors=15))
            kp = _knn_preservation(X_sc, Z, k=15)
            geom_rows.append({"method": method, "seed": seed, "trustworthiness_15": tw, "knn_preservation_15": kp, "embed_wall_seconds": wsec})
            for hmode in heads:
                y_pred, hmeta = cluster_embedding(Z, mode=hmode, n_clusters=n_sc, seed=seed)
                k_found = int(hmeta["n_clusters_found"])
                if hmode in ("leiden_exact_k", "gmm_oracle_k", "kmeans_oracle_k"):
                    assert k_found == n_sc
                cm = compute_classification_metrics(y_sc, y_pred, thin_fraction_threshold=thin_thr)
                sc_rows.append({
                    "dataset": "paul15_scrna",
                    "method": method,
                    "seed": seed,
                    "clustering_head": hmode,
                    "n_pred_clusters": k_found,
                    "k_abs_error": abs(k_found - n_sc),
                    "macro_f1": float(cm["macro_f1"]),
                    "micro_f1": float(cm["micro_f1"]),
                    "balanced_accuracy": float(cm["balanced_accuracy"]),
                    "ari": float(cm["ari"]),
                    "ami": float(cm["ami"]),
                    "nmi": float(cm["nmi"]),
                    "embed_wall_seconds": wsec,
                })
                if hmode == "leiden_exact_k" and method in ("CLARIM", "CLARIM-Open"):
                    aris_by_seed.append((float(cm["ari"]), seed, Z))
        if method in ("CLARIM", "CLARIM-Open"):
            aris_by_seed.sort(key=lambda x: x[0])
            med_ari, med_seed, med_Z = aris_by_seed[len(aris_by_seed) // 2]
            um = umap.UMAP(n_neighbors=15, min_dist=0.3, random_state=med_seed).fit_transform(med_Z)
            sc_umaps[f"paul15__{method}__umap"] = um.astype(np.float32)
            sc_umaps[f"paul15__{method}__med_seed"] = np.array([med_seed], dtype=np.int64)
            sc_umaps[f"paul15__{method}__med_ari"] = np.array([med_ari], dtype=np.float64)
    pd.DataFrame(sc_rows).to_csv(out_dir / "phase5_p0_scrna_raw.tsv", sep="\t", index=False)
    pd.DataFrame(geom_rows).to_csv(out_dir / "phase5_p0_scrna_geom.tsv", sep="\t", index=False)
    print("DONE_SCRNA_P0", flush=True)

    bio_specs = [
        ("HBRC1", proc / "tier1_dev" / "hbrc1_visium_blockA_sec1.h5ad", "leiden_exact_k", ["ERBB2", "EPCAM", "ESR1", "KRT8", "MUC1", "FASN", "CD74", "IGHG1", "PTPRC", "COL1A1"]),
        ("HER2_H1", proc / "tier2_ext_her2st" / "her2st_H1.h5ad", "leiden_exact_k", ["ERBB2", "ESR1", "KRT8", "KRT18", "KRT19", "MUC1", "FASN", "CD74", "IGHG1", "CD3D", "COL1A1", "FABP4"]),
        ("DLPFC_151673", proc / "tier2_heldout_validation" / "maynard_dlpfc_151673.h5ad", "gmm_oracle_k", ["MOBP", "MBP", "SNAP25", "PCP4", "HPCAL1", "CCK", "RORB", "AQP4"]),
        ("STARmap_BY3", proc / "tier3_ext_crossplatform" / "starmap_mouse_visual_cortex_by3.h5ad", "leiden_exact_k", []),
    ]
    rng = np.random.default_rng(2026)
    purif_rows: List[Dict[str, object]] = []
    kw_comp_rows: List[Dict[str, object]] = []
    dot_rows: List[Dict[str, object]] = []
    npz_out: Dict[str, np.ndarray] = dict(sc_umaps)
    npz_out["paul15__y_true"] = y_sc_int
    for mg in ("Gata1", "Klf1", "Mpo", "Elane", "Irf8", "Prss34", "Pf4", "Car2"):
        if mg in adata_sc.var_names:
            vx = adata_sc[:, mg].X
            npz_out[f"paul15__marker_{mg}"] = (vx.toarray().ravel() if sparse.issparse(vx) else np.asarray(vx).ravel()).astype(np.float32)
    meta_out: Dict[str, object] = {"paul15__domains": sc_doms}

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
        npz_out[f"{tag}__coords"] = coords
        npz_out[f"{tag}__y_true"] = y_int
        meta_out[f"{tag}__domains"] = dom_names
        meta_out[f"{tag}__metrics"] = {}

        for mname in ("CLARIM-Open", "CLARIM-EdgeBasis", "CLARIM-Edge", "GraphPCA", "CLARIM"):
            sub_df = df_sp[(df_sp["slice_id"] == h5p.stem) & (df_sp["method"] == mname) & (df_sp["clustering_head"] == hmode)].sort_values("macro_f1")
            med_row = sub_df.iloc[len(sub_df) // 2]
            med_seed = int(med_row["seed"])
            res = _run_spatial_cpu(mname, X, coords, p2_params, cal_params, seed=med_seed, return_edge_history=(mname in ("CLARIM", "CLARIM-EdgeBasis", "CLARIM-Edge") and tag in ("HBRC1", "HER2_H1", "STARmap_BY3")))
            yp_raw, _ = cluster_embedding(res["Z"], mode=hmode, n_clusters=n_true, seed=med_seed)
            yp_al = _hungarian_align(y_int, yp_raw, n_true)
            npz_out[f"{tag}__{mname}__pred"] = yp_al
            meta_out[f"{tag}__metrics"][mname] = {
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

            if mname in ("CLARIM", "CLARIM-EdgeBasis", "CLARIM-Edge") and tag in ("HBRC1", "HER2_H1", "STARmap_BY3"):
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
                        npz_out[f"HBRC1__{lbl}_w"] = np.asarray(triu.data, dtype=np.float32)
                        npz_out[f"HBRC1__{lbl}_same"] = (y_int[triu.row] == y_int[triu.col]).astype(np.int8)

            if markers and mname in ("CLARIM-Open", "CLARIM-EdgeBasis", "GraphPCA", "CLARIM"):
                present = [g for g in markers if g in adata.var_names]
                pvals = []
                tmp_kw = []
                for g in present:
                    vx = adata[:, g].X
                    v = vx.toarray().ravel() if sparse.issparse(vx) else np.asarray(vx).ravel()
                    groups = [v[yp_al == ci] for ci in range(n_true) if np.sum(yp_al == ci) >= 2]
                    if len(groups) >= 2 and np.std(v) > 1e-12:
                        h_stat, p_val = kruskal(*groups)
                    else:
                        h_stat, p_val = 0.0, 1.0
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
                    kw_comp_rows.append(rec)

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
                                npz_out[f"HBRC1__marker_{mg}"] = (vx.toarray().ravel() if sparse.issparse(vx) else np.asarray(vx).ravel()).astype(np.float32)

    pd.DataFrame(purif_rows).to_csv(out_dir / "phase5_edge_purif_controlled.tsv", sep="\t", index=False)
    pd.DataFrame(kw_comp_rows).to_csv(out_dir / "phase5_marker_kruskal_by_method.tsv", sep="\t", index=False)
    pd.DataFrame(dot_rows).to_csv(out_dir / "phase5_marker_dotplot.tsv", sep="\t", index=False)
    np.savez_compressed(out_dir / "phase5_bio_viz_bundle.npz", **npz_out)
    (out_dir / "phase5_bio_viz_meta.json").write_text(json.dumps(meta_out, indent=2))
    print("DONE_PHASE5_P0_ALL", flush=True)


if __name__ == "__main__":
    main()
