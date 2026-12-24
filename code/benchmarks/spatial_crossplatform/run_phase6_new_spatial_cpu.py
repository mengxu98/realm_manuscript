import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.spatial import Delaunay
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.adaptive_graph import run_adaptive_spectral_clr, run_denoise_regraph_2step
from baselines.classical_manifold import run_spectral_clustering_embedding
from baselines.spatial_linear import run_banksy, run_graphpca
from eval.clustering_heads import cluster_embedding
from eval.metrics import compute_classification_metrics
from eval.stavag_verification import evaluate_stavag_heldout_boundaries
from realm.iterative_manifold import run_clarim, run_iterative_manifold
from realm.sparse_solver import build_symmetric_knn_affinity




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


def _delaunay_adjacency_pruned(coords: np.ndarray, distance_percentile: float = 99.0) -> sparse.csr_matrix:
    n = coords.shape[0]
    tri = Delaunay(coords)
    simplices = tri.simplices
    edges = np.vstack([
        simplices[:, [0, 1]],
        simplices[:, [1, 2]],
        simplices[:, [2, 0]],
    ])
    u = np.concatenate([edges[:, 0], edges[:, 1]])
    v = np.concatenate([edges[:, 1], edges[:, 0]])
    dists = np.linalg.norm(coords[u] - coords[v], axis=1)
    dist_mat = sparse.csr_matrix((dists, (u, v)), shape=(n, n))
    dist_mat.sum_duplicates()
    conn_mat = sparse.csr_matrix((np.ones_like(dists), (u, v)), shape=(n, n))
    conn_mat.sum_duplicates()
    conn_mat.data[:] = 1.0
    nz = dist_mat.data[dist_mat.data > 0]
    if nz.size > 0:
        thr = float(np.percentile(nz, distance_percentile))
        dist_coo = dist_mat.tocoo()
        km = dist_coo.data <= thr
        conn_mat = sparse.csr_matrix((np.ones(int(np.sum(km)), dtype=np.float32), (dist_coo.row[km], dist_coo.col[km])), shape=(n, n))
    conn_mat = conn_mat.astype(bool)
    conn_mat.setdiag(False)
    conn_mat.eliminate_zeros()
    return conn_mat.tocsr()


def _cellcharter_aggregate_neighbors(adj: sparse.csr_matrix, X: np.ndarray, n_layers: int = 3) -> np.ndarray:
    adj_b = adj.astype(bool).tocsr()
    adj_b.setdiag(False)
    adj_b.eliminate_zeros()
    adj_hop = adj_b.copy()
    adj_visited = adj_b.copy().tolil()
    adj_visited.setdiag(True)
    adj_visited = adj_visited.tocsr()
    blocks = [X]
    for hop_i in range(1, n_layers + 1):
        if hop_i > 1:
            next_hop = (adj_hop @ adj_b).astype(bool)
            adj_hop = (next_hop > adj_visited).tocsr()
            adj_hop.eliminate_zeros()
            adj_visited = (adj_visited + adj_hop).astype(bool).tocsr()
        deg = np.asarray(adj_hop.sum(axis=1)).ravel().astype(np.float64)
        inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1e-12), 0.0)
        adj_norm = sparse.diags(inv_deg) @ adj_hop.astype(np.float64)
        blocks.append(adj_norm @ X)
    return np.hstack(blocks)


def _run_cellcharter_cpu(X: np.ndarray, coords: np.ndarray, seed: int) -> Dict[str, object]:
    t0 = time.perf_counter()
    n_pca = min(20, X.shape[1], X.shape[0] - 1)
    X_pca = PCA(n_components=n_pca, random_state=int(seed)).fit_transform(X)
    adj = _delaunay_adjacency_pruned(coords, distance_percentile=99.0)
    Z_raw = _cellcharter_aggregate_neighbors(adj, X_pca, n_layers=3)
    Z = StandardScaler().fit_transform(Z_raw)
    return {"Z": np.asarray(Z, dtype=np.float64), "wall_seconds": float(time.perf_counter() - t0)}


def _standardize_and_split(adata: ad.AnnData, cfg: Dict, dataset: str, donor_id: str, slice_id: str, modality: str) -> ad.AnnData:
    prep = cfg["preprocessing"]
    adata = adata.copy()
    adata.var_names_make_unique()
    if sparse.issparse(adata.X):
        adata.X = adata.X.tocsr().astype(np.float32)
    else:
        adata.X = np.asarray(adata.X, dtype=np.float32)
    sc.pp.filter_cells(adata, min_genes=int(prep["min_genes_per_spot"]))
    sc.pp.filter_genes(adata, min_cells=int(prep["min_cells_per_gene"]))
    adata.layers["raw_counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=float(prep["target_sum"]))
    sc.pp.log1p(adata)
    n_hvg = min(int(prep["n_hvg"]), max(1, adata.n_vars // 2))
    sc.pp.highly_variable_genes(adata, n_top_genes=n_hvg, flavor="seurat")
    hv_mask = np.asarray(adata.var["highly_variable"].values, dtype=bool)
    non_hv_idx = np.where(~hv_mask)[0]
    max_st = int(prep["stavag_heldout_genes"]["max_genes"])
    st_mask = np.zeros(adata.n_vars, dtype=bool)
    sub_X = adata.X[:, non_hv_idx]
    if sparse.issparse(sub_X):
        mean = np.asarray(sub_X.mean(axis=0)).ravel()
        mean_sq = np.asarray(sub_X.power(2).mean(axis=0)).ravel()
        var_non = np.maximum(mean_sq - mean * mean, 0.0)
    else:
        var_non = np.var(sub_X, axis=0)
    order = np.argsort(var_non)[::-1][: min(max_st, len(non_hv_idx))]
    st_mask[non_hv_idx[order]] = True
    assert not np.any(hv_mask & st_mask)
    adata.var["stavag_heldout"] = st_mask
    adata.obs["dataset"] = dataset
    adata.obs["donor_id"] = donor_id
    adata.obs["slice_id"] = slice_id
    adata.obs["tier"] = "tier3_blind_external_reinforce"
    adata.obs["modality"] = modality
    adata.uns["n_hvg"] = int(np.sum(hv_mask))
    adata.uns["n_stavag_heldout"] = int(np.sum(st_mask))
    return adata


def prepare_new_cohorts(data_root: Path, cfg: Dict) -> List[Tuple[str, str, str, Path]]:
    out_dir = data_root / "processed" / "tier3_ext_new_cohorts"
    out_dir.mkdir(parents=True, exist_ok=True)
    built: List[Tuple[str, str, str, Path]] = []
    manifest: List[Dict[str, object]] = []

    p_mba = data_root / "raw" / "mouse_brain_ant1"
    a_mba = sc.read_10x_h5(p_mba / "V1_Mouse_Brain_Sagittal_Anterior_filtered_feature_bc_matrix.h5")
    a_mba.var_names_make_unique()
    meta_mba = pd.read_csv(p_mba / "metadata.tsv", sep="\t", index_col=0)
    pos_mba = pd.read_csv(
        p_mba / "spatial" / "tissue_positions_list.csv",
        header=None,
        names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"],
    ).set_index("barcode")
    common_mba = a_mba.obs_names.intersection(meta_mba.index).intersection(pos_mba.index)
    a_mba = a_mba[common_mba].copy()
    a_mba.obsm["spatial"] = pos_mba.loc[common_mba, ["pxl_col", "pxl_row"]].to_numpy(dtype=np.float64)
    a_mba.obs["domain"] = pd.Categorical(meta_mba.loc[common_mba, "ground_truth"].astype(str).values)
    a_mba = _standardize_and_split(a_mba, cfg, "mouse_brain_ant1", "MBA1", "mouse_brain_ant1", "spatial_visium")
    mba_path = out_dir / "mouse_brain_ant1.h5ad"
    a_mba.write_h5ad(mba_path)
    built.append(("tier3_blind_external_reinforce", "mouse_brain_ant1", "MBA1", mba_path))
    manifest.append({
        "dataset": "mouse_brain_ant1",
        "donor_id": "MBA1",
        "slice_id": "mouse_brain_ant1",
        "n_obs": int(a_mba.n_obs),
        "n_vars": int(a_mba.n_vars),
        "n_hvg": int(a_mba.uns["n_hvg"]),
        "n_stavag_heldout": int(a_mba.uns["n_stavag_heldout"]),
        "n_domains": int(a_mba.obs["domain"].nunique()),
        "path": str(mba_path),
    })
    print(f"FROZEN_MBA n_obs={a_mba.n_obs} n_vars={a_mba.n_vars} hvg={a_mba.uns['n_hvg']} st={a_mba.uns['n_stavag_heldout']} K={a_mba.obs['domain'].nunique()}", flush=True)

    p_mel = data_root / "raw" / "melanoma_thrane"
    a_mel = ad.read_h5ad(p_mel / "Melanoma_filtered_feature_bc_matrix.h5")
    a_mel.var_names_make_unique()
    ann_mel = pd.read_csv(p_mel / "manual_annotations.csv", index_col=0)
    crd_mel = pd.read_csv(p_mel / "coordinates.csv", index_col=0)
    valid_ann = ann_mel.dropna()
    common_mel = a_mel.obs_names.intersection(valid_ann.index).intersection(crd_mel.index)
    a_mel = a_mel[common_mel].copy()
    a_mel.obsm["spatial"] = crd_mel.loc[common_mel, ["axis_1", "axis_2"]].to_numpy(dtype=np.float64)
    lbl_map = {0: "Melanoma", 1: "Lymphoid", 2: "Stroma", 3: "Unannotated_border"}
    raw_lbls = [lbl_map[int(float(v))] for v in valid_ann.loc[common_mel].iloc[:, 0].values]
    a_mel.obs["domain"] = pd.Categorical(raw_lbls)
    a_mel = _standardize_and_split(a_mel, cfg, "melanoma_thrane", "Melanoma_ST", "melanoma_thrane", "spatial_legacy_st")
    mel_path = out_dir / "melanoma_thrane.h5ad"
    a_mel.write_h5ad(mel_path)
    built.append(("tier3_blind_external_reinforce", "melanoma_thrane", "Melanoma_ST", mel_path))
    manifest.append({
        "dataset": "melanoma_thrane",
        "donor_id": "Melanoma_ST",
        "slice_id": "melanoma_thrane",
        "n_obs": int(a_mel.n_obs),
        "n_vars": int(a_mel.n_vars),
        "n_hvg": int(a_mel.uns["n_hvg"]),
        "n_stavag_heldout": int(a_mel.uns["n_stavag_heldout"]),
        "n_domains": int(a_mel.obs["domain"].nunique()),
        "path": str(mel_path),
    })
    print(f"FROZEN_MEL n_obs={a_mel.n_obs} n_vars={a_mel.n_vars} hvg={a_mel.uns['n_hvg']} st={a_mel.uns['n_stavag_heldout']} K={a_mel.obs['domain'].nunique()} doms={a_mel.obs['domain'].value_counts().to_dict()}", flush=True)

    pd.DataFrame(manifest).to_csv(data_root / "runs" / "phase6_reinforce" / "new_spatial_cohorts_manifest.tsv", sep="\t", index=False)
    return built


def _run_method(method: str, X: np.ndarray, coords: np.ndarray, cal_params: Dict[str, object], seed: int) -> Dict[str, object]:
    if method == "CLARIM":
        return run_clarim(
            X,
            coords,
            variant="CLARIM",
            compute_commutator=False,
            seed=seed,
            **{k: v for k, v in cal_params.items() if k not in ("tilde_eta_s", "tilde_eta_e", "macro_resolution")},
            tilde_eta_s=float(cal_params["tilde_eta_s"]),
            tilde_eta_e=float(cal_params["tilde_eta_e"]),
            macro_resolution=float(cal_params["macro_resolution"]),
        )
    if method == "CLARIM-EdgeBasis":
        return run_clarim(
            X,
            coords,
            variant="CLARIM-EdgeBasis",
            compute_commutator=False,
            seed=seed,
            **{k: v for k, v in cal_params.items() if k not in ("tilde_eta_s", "tilde_eta_e", "macro_resolution")},
            tilde_eta_s=float(cal_params["tilde_eta_s"]),
            tilde_eta_e=float(cal_params["tilde_eta_e"]),
            macro_resolution=float(cal_params["macro_resolution"]),
        )
    if method == "CLARIM-Edge":
        return run_clarim(
            X,
            coords,
            variant="CLARIM-Edge",
            compute_commutator=False,
            seed=seed,
            **{k: v for k, v in cal_params.items() if k not in ("tilde_eta_s", "tilde_eta_e", "macro_resolution")},
            tilde_eta_s=float(cal_params["tilde_eta_s"]),
            tilde_eta_e=float(cal_params["tilde_eta_e"]),
            macro_resolution=float(cal_params["macro_resolution"]),
        )
    if method == "CLARIM-Macro":
        return run_iterative_manifold(X, coords, variant="A2_MacroOnly", compute_commutator=False, seed=seed, **cal_params)
    if method == "CLARIM-Open":
        return run_iterative_manifold(X, coords, variant="A0_OpenLoop", compute_commutator=False, seed=seed, **cal_params)
    if method == "GraphPCA":
        return run_graphpca(X, coords, lam=2.0, k_spat=6, d=20, seed=seed)
    if method == "BANKSY":
        return run_banksy(X, coords, lam_m=0.8, k_geom=15, d=20, seed=seed)
    if method == "CellCharter":
        return _run_cellcharter_cpu(X, coords, seed=seed)
    if method == "Spectral_Coupled":
        return run_spectral_clustering_embedding(X, coords, k_spat=6, k_expr=15, omega=0.6, d=20, seed=seed)
    if method == "DenoiseRegraph_2Step":
        return run_denoise_regraph_2step(X, coords, k_spat=6, k_expr=15, omega=0.6, d=20, seed=seed)
    if method == "AdaptiveSpectral_CLR":
        return run_adaptive_spectral_clr(X, coords, k_spat=6, k_expr=15, omega=0.6, d=20, seed=seed)
    raise ValueError(method)


def main() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "data" / "configs" / "benchmark_protocol.yaml").read_text())
    cal_params = dict(yaml.safe_load((REPO_ROOT / "data" / "configs" / "frozen_phase35_calibrated.yaml").read_text())["parameters"])
    thin_thr = float(cfg["metrics"]["thin_domain_fraction_threshold"])
    data_root = Path(os.environ.get("REALM_DATA_ROOT", "data"))
    out_dir = data_root / "runs" / "phase6_reinforce"
    out_dir.mkdir(parents=True, exist_ok=True)

    slices = prepare_new_cohorts(data_root, cfg)
    methods = [
        "CLARIM",
        "CLARIM-EdgeBasis",
        "CLARIM-Edge",
        "CLARIM-Macro",
        "CLARIM-Open",
        "GraphPCA",
        "BANKSY",
        "CellCharter",
        "Spectral_Coupled",
        "DenoiseRegraph_2Step",
        "AdaptiveSpectral_CLR",
    ]
    seeds = [11, 19, 29, 41, 53]
    heads = ("leiden_exact_k", "gmm_oracle_k", "kmeans_oracle_k", "leiden_estimated_k")
    rows: List[Dict[str, object]] = []
    viz_npz: Dict[str, np.ndarray] = {}
    viz_meta: Dict[str, object] = {}

    for tier, dataset, donor_id, h5p in slices:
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
        doms = sorted(np.unique(y_true).tolist())
        dmap = {d: i for i, d in enumerate(doms)}
        y_int = np.array([dmap[d] for d in y_true], dtype=np.int64)
        n_true = len(doms)
        ref_adj = build_symmetric_knn_affinity(coords, k=6)
        viz_npz[f"{slice_id}__coords"] = coords.astype(np.float32)
        viz_npz[f"{slice_id}__y_true"] = y_int
        viz_meta[f"{slice_id}__domains"] = doms

        for method in methods:
            cand: List[Tuple[float, int, np.ndarray, float]] = []
            for seed in seeds:
                res = _run_method(method, X, coords, cal_params, seed=seed)
                Z = res["Z"]
                wsec = float(res["wall_seconds"])
                for hmode in heads:
                    y_pred, hmeta = cluster_embedding(Z, mode=hmode, n_clusters=n_true, seed=seed)
                    k_found = int(hmeta["n_clusters_found"])
                    if hmode in ("leiden_exact_k", "gmm_oracle_k", "kmeans_oracle_k"):
                        assert k_found == n_true
                    cm = compute_classification_metrics(y_true, y_pred, thin_fraction_threshold=thin_thr)
                    sm = evaluate_stavag_heldout_boundaries(X_st, y_pred, ref_adj)
                    rows.append({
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
                    })
                    if hmode == "leiden_exact_k":
                        cand.append((float(cm["macro_f1"]), seed, _hungarian_align(y_int, y_pred, n_true), float(cm["ari"])))
            cand.sort(key=lambda x: x[0])
            med = cand[len(cand) // 2]
            viz_npz[f"{slice_id}__{method}__pred"] = med[2]
            viz_meta[f"{slice_id}__{method}"] = {"med_seed": int(med[1]), "med_macro_f1": float(med[0]), "med_ari": float(med[3])}
            print(f"DONE_NEW_CPU {slice_id} {method} med_f1={med[0]:.4f} med_ari={med[3]:.4f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "new_spatial_cpu_raw.tsv", sep="\t", index=False)
    np.savez_compressed(out_dir / "new_spatial_cpu_viz.npz", **viz_npz)
    (out_dir / "new_spatial_cpu_viz_meta.json").write_text(json.dumps(viz_meta, indent=2))
    summ = df.groupby(["slice_id", "clustering_head", "method"], as_index=False)[["macro_f1", "ari", "nmi", "stavag_adj_r2", "embed_wall_seconds"]].mean()
    summ.to_csv(out_dir / "new_spatial_cpu_summary.tsv", sep="\t", index=False)
    print("\n=== NEW SPATIAL CPU SUMMARY ===", flush=True)
    print(summ[summ["clustering_head"].isin(["leiden_exact_k", "gmm_oracle_k"])].to_string(index=False), flush=True)
    print("ALL_NEW_SPATIAL_CPU_DONE", flush=True)


if __name__ == "__main__":
    main()
