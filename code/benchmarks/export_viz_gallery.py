import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.spatial import Delaunay
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import umap

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT / "code" / "methods", REPO_ROOT / "code" / "functions"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import realm.sparse_solver as _realm_sparse_solver
_src_pkg = types.ModuleType("src")
_src_pkg.sparse_solver = _realm_sparse_solver
sys.modules["src"] = _src_pkg
sys.modules["src.sparse_solver"] = _realm_sparse_solver

from baselines.classical_manifold import run_diffusion_maps, run_laplacian_eigenmaps, run_pca_baseline
from baselines.spatial_linear import run_banksy, run_graphpca
from eval.clustering_heads import cluster_embedding
from eval.metrics import compute_classification_metrics
from realm.realm_fast import _load_realm_cpp_lib, run_realm_cpp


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
    return np.array([mapping[int(v)] for v in y_pred], dtype=np.int16)


def _delaunay_adjacency_pruned(coords: np.ndarray, distance_percentile: float = 99.0) -> sparse.csr_matrix:
    n = coords.shape[0]
    tri = Delaunay(coords)
    simplices = tri.simplices
    edges = np.vstack([simplices[:, [0, 1]], simplices[:, [1, 2]], simplices[:, [2, 0]]])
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


def _run_cellcharter(X: np.ndarray, coords: np.ndarray, seed: int) -> Dict[str, object]:
    n_pca = min(20, X.shape[1], X.shape[0] - 1)
    X_pca = PCA(n_components=n_pca, random_state=int(seed)).fit_transform(X)
    adj_b = _delaunay_adjacency_pruned(coords, distance_percentile=99.0).astype(bool).tocsr()
    adj_hop = adj_b.copy()
    adj_visited = adj_b.copy().tolil()
    adj_visited.setdiag(True)
    adj_visited = adj_visited.tocsr()
    blocks = [X_pca]
    for hop_i in range(1, 4):
        if hop_i > 1:
            next_hop = (adj_hop @ adj_b).astype(bool)
            adj_hop = (next_hop > adj_visited).tocsr()
            adj_hop.eliminate_zeros()
            adj_visited = (adj_visited + adj_hop).astype(bool).tocsr()
        deg = np.asarray(adj_hop.sum(axis=1)).ravel().astype(np.float64)
        inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1e-12), 0.0)
        blocks.append((sparse.diags(inv_deg) @ adj_hop.astype(np.float64)) @ X_pca)
    Z = StandardScaler().fit_transform(np.hstack(blocks))
    return {"Z": np.asarray(Z, dtype=np.float64)}


def _load_h5(h5p: Path) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, List[str], np.ndarray]:
    adata = ad.read_h5ad(h5p)
    if "highly_variable" in adata.var.columns:
        hv = np.asarray(adata.var["highly_variable"].values, dtype=bool)
        X_sub = adata.X[:, hv]
    else:
        X_sub = adata.X
    X = X_sub.toarray().astype(np.float64) if sparse.issparse(X_sub) else np.asarray(X_sub, dtype=np.float64)
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64) if "spatial" in adata.obsm else None
    y_str = np.asarray(adata.obs["domain"].astype(str).values)
    doms = sorted(np.unique(y_str).tolist())
    dmap = {d: i for i, d in enumerate(doms)}
    y_int = np.array([dmap[d] for d in y_str], dtype=np.int16)
    return X, coords, y_str, doms, y_int


def _embed_spatial(method: str, X: np.ndarray, coords: np.ndarray, seed: int, n_jobs: int = 8) -> Dict[str, object]:
    if method == "REALM":
        return run_realm_cpp(X, coords, omega=0.6, seed=seed, n_jobs=n_jobs)
    if method == "static":
        return run_realm_cpp(X, coords, omega=0.6, seed=seed, n_jobs=n_jobs, update_edges=False, update_basis=False, use_macro=False)
    if method == "wo_edge":
        return run_realm_cpp(X, coords, omega=0.6, seed=seed, n_jobs=n_jobs, update_edges=False, update_basis=True, use_macro=True)
    if method == "wo_mb":
        return run_realm_cpp(X, coords, omega=0.6, seed=seed, n_jobs=n_jobs, update_edges=True, update_basis=False, use_macro=False)
    if method == "GraphPCA":
        return run_graphpca(X, coords, seed=seed)
    if method == "BANKSY":
        return run_banksy(X, coords, seed=seed)
    if method == "CellCharter":
        return _run_cellcharter(X, coords, seed=seed)
    raise ValueError(method)


def _pick_median_seed(df_sp: pd.DataFrame, slice_stem: str, method_key: str, head: str, default_seed: int = 29) -> int:
    sub = df_sp[(df_sp["slice_id"] == slice_stem) & (df_sp["method"] == method_key) & (df_sp["clustering_head"] == head)].sort_values("macro_f1")
    if len(sub) == 0:
        return default_seed
    return int(sub.iloc[len(sub) // 2]["seed"])


def main() -> None:
    os.environ["OMP_NUM_THREADS"] = "8"
    _load_realm_cpp_lib()
    t_all = time.perf_counter()

    data_root = Path(os.environ.get("REALM_DATA_ROOT", "data"))
    proc = data_root / "processed"
    out_dir = Path(os.environ.get("REALM_OUT_DIR", "results/benchmark_runs"))
    out_dir.mkdir(parents=True, exist_ok=True)

    df_sp = pd.read_csv(out_dir / "spatial_all_raw.tsv", sep="\t")

    sp_npz: Dict[str, np.ndarray] = {}
    sp_meta: Dict[str, object] = {}
    traj_rows: List[Dict[str, object]] = []

    specs = [
        ("mouse_brain_ant1", proc / "tier3_ext_new_cohorts" / "mouse_brain_ant1.h5ad", "leiden_exact_k", ["REALM", "static", "GraphPCA", "BANKSY", "CellCharter"], True),
        ("xenium_rep1_roi", proc / "tier3_ext_xenium_breast" / "xenium_rep1_tumor_roi.h5ad", "leiden_exact_k", ["REALM", "static", "GraphPCA", "BANKSY", "CellCharter"], True),
        ("xenium_rep2_roi", proc / "tier3_ext_xenium_breast" / "xenium_rep2_tumor_roi.h5ad", "leiden_exact_k", ["REALM", "static", "GraphPCA", "BANKSY", "CellCharter"], False),
        ("melanoma_thrane", proc / "tier3_ext_new_cohorts" / "melanoma_thrane.h5ad", "leiden_exact_k", ["REALM", "wo_mb", "static", "GraphPCA", "BANKSY", "CellCharter"], True),
        ("starmap_by3", proc / "tier3_ext_crossplatform" / "starmap_mouse_visual_cortex_by3.h5ad", "leiden_exact_k", ["REALM", "static", "GraphPCA", "BANKSY", "CellCharter"], True),
        ("her2_A1", proc / "tier2_ext_her2st" / "her2st_A1.h5ad", "leiden_exact_k", ["REALM", "wo_edge", "GraphPCA", "BANKSY", "CellCharter"], False),
        ("her2_B1", proc / "tier2_ext_her2st" / "her2st_B1.h5ad", "leiden_exact_k", ["REALM", "wo_edge", "GraphPCA", "BANKSY", "CellCharter"], False),
        ("her2_C1", proc / "tier2_ext_her2st" / "her2st_C1.h5ad", "leiden_exact_k", ["REALM", "wo_edge", "GraphPCA", "BANKSY", "CellCharter"], False),
        ("her2_G2", proc / "tier2_ext_her2st" / "her2st_G2.h5ad", "leiden_exact_k", ["REALM", "wo_edge", "GraphPCA", "BANKSY", "CellCharter"], False),
        ("dlpfc_151670", proc / "tier2_heldout_validation" / "maynard_dlpfc_151670.h5ad", "gmm_oracle_k", ["REALM", "static", "GraphPCA", "BANKSY", "CellCharter"], False),
        ("dlpfc_151675", proc / "tier2_heldout_validation" / "maynard_dlpfc_151675.h5ad", "gmm_oracle_k", ["REALM", "static", "GraphPCA", "BANKSY", "CellCharter"], False),
    ]

    map_var = {"REALM": "CLARIM", "static": "CLARIM-Open", "wo_edge": "CLARIM-Macro", "wo_mb": "CLARIM-Edge"}

    for tag, h5p, head, methods, log_traj in specs:
        t0 = time.perf_counter()
        X, coords, y_str, doms, y_int = _load_h5(h5p)
        n_true = len(doms)
        sp_npz[f"{tag}__coords"] = coords.astype(np.float32)
        sp_npz[f"{tag}__y_true"] = y_int
        sp_meta[f"{tag}__domains"] = doms
        sp_meta[f"{tag}__head"] = head
        sp_meta[f"{tag}__metrics"] = {}
        for m in methods:
            seed = _pick_median_seed(df_sp, h5p.stem, map_var[m], head, 29) if m in map_var else 29
            res = _embed_spatial(m, X, coords, seed=seed, n_jobs=8)
            yp_raw, _ = cluster_embedding(res["Z"], mode=head, n_clusters=n_true, seed=seed)
            yp_al = _hungarian_align(y_int, yp_raw, n_true)
            cm = compute_classification_metrics(y_str, yp_raw, thin_fraction_threshold=0.12)
            sp_npz[f"{tag}__{m}__pred"] = yp_al
            sp_meta[f"{tag}__metrics"][m] = {
                "seed": int(seed),
                "macro_f1": float(cm["macro_f1"]),
                "ari": float(cm["ari"]),
                "nmi": float(cm["nmi"]),
            }
            if log_traj and m == "REALM" and "trajectory" in res:
                e0 = float(res["trajectory"][0]["energy"])
                for tr in res["trajectory"]:
                    traj_rows.append({
                        "cohort": tag,
                        "iter": int(tr["iter"]),
                        "energy": float(tr["energy"]),
                        "rel_energy": float(tr["energy"] / max(abs(e0), 1e-12)),
                        "cg_rel_residual": float(tr["max_cg_rel_residual"]),
                    })
        print(f"DONE_SLICE {tag} ({len(y_int)} obs, {time.perf_counter() - t0:.1f}s)", flush=True)

    for tag, h5p in [
        ("HBRC1", proc / "tier1_dev" / "hbrc1_visium_blockA_sec1.h5ad"),
        ("HER2_H1", proc / "tier2_ext_her2st" / "her2st_H1.h5ad"),
        ("DLPFC_151673", proc / "tier2_heldout_validation" / "maynard_dlpfc_151673.h5ad"),
    ]:
        X, coords, _, _, _ = _load_h5(h5p)
        res = run_realm_cpp(X, coords, omega=0.6, seed=19, n_jobs=8)
        e0 = float(res["trajectory"][0]["energy"])
        for tr in res["trajectory"]:
            traj_rows.append({
                "cohort": tag,
                "iter": int(tr["iter"]),
                "energy": float(tr["energy"]),
                "rel_energy": float(tr["energy"] / max(abs(e0), 1e-12)),
                "cg_rel_residual": float(tr["max_cg_rel_residual"]),
            })

    for tag, h5p, run_leiden in [
        ("xenium_rep1_ws", proc / "tier3_ext_xenium_breast" / "xenium_rep1_ws.h5ad", True),
        ("xenium_rep2_ws", proc / "tier3_ext_xenium_breast" / "xenium_rep2_ws.h5ad", False),
    ]:
        t0 = time.perf_counter()
        X, coords, y_str, doms, y_int = _load_h5(h5p)
        n_true = len(doms)
        sp_npz[f"{tag}__coords"] = coords.astype(np.float32)
        sp_npz[f"{tag}__y_true"] = y_int
        sp_meta[f"{tag}__domains"] = doms
        sp_meta[f"{tag}__metrics"] = {}
        for m in ("REALM", "static", "BANKSY", "GraphPCA", "CellCharter"):
            res = _embed_spatial(m, X, coords, seed=19, n_jobs=8)
            yp_km, _ = cluster_embedding(res["Z"], mode="kmeans_oracle_k", n_clusters=n_true, seed=19)
            al_km = _hungarian_align(y_int, yp_km, n_true)
            cm_km = compute_classification_metrics(y_str, yp_km, thin_fraction_threshold=0.12)
            sp_npz[f"{tag}__{m}__kmeans"] = al_km
            sp_meta[f"{tag}__metrics"][f"{m}__kmeans"] = {
                "seed": 19,
                "macro_f1": float(cm_km["macro_f1"]),
                "ari": float(cm_km["ari"]),
                "nmi": float(cm_km["nmi"]),
            }
            if run_leiden and m in ("REALM", "CellCharter"):
                yp_lk, _ = cluster_embedding(res["Z"], mode="leiden_exact_k", n_clusters=n_true, seed=19)
                al_lk = _hungarian_align(y_int, yp_lk, n_true)
                cm_lk = compute_classification_metrics(y_str, yp_lk, thin_fraction_threshold=0.12)
                sp_npz[f"{tag}__{m}__leiden"] = al_lk
                sp_meta[f"{tag}__metrics"][f"{m}__leiden"] = {
                    "seed": 19,
                    "macro_f1": float(cm_lk["macro_f1"]),
                    "ari": float(cm_lk["ari"]),
                    "nmi": float(cm_lk["nmi"]),
                }
            if m == "REALM" and tag == "xenium_rep1_ws" and "trajectory" in res:
                e0 = float(res["trajectory"][0]["energy"])
                for tr in res["trajectory"]:
                    traj_rows.append({
                        "cohort": tag,
                        "iter": int(tr["iter"]),
                        "energy": float(tr["energy"]),
                        "rel_energy": float(tr["energy"] / max(abs(e0), 1e-12)),
                        "cg_rel_residual": float(tr["max_cg_rel_residual"]),
                    })
        print(f"DONE_WS {tag} ({len(y_int)} obs, {time.perf_counter() - t0:.1f}s)", flush=True)

    sc_npz: Dict[str, np.ndarray] = {}
    sc_meta: Dict[str, object] = {}
    for sc_tag, h5p in [
        ("paul15", proc / "tier3_locked_test_and_controls" / "paul15_scrna_secondary.h5ad"),
        ("pbmc3k", proc / "tier3_locked_test_and_controls" / "pbmc3k_scrna_human.h5ad"),
    ]:
        t0 = time.perf_counter()
        X, _, y_str, doms, y_int = _load_h5(h5p)
        n_sc = len(doms)
        sc_npz[f"{sc_tag}__y_true"] = y_int
        sc_meta[f"{sc_tag}__domains"] = doms
        sc_meta[f"{sc_tag}__metrics"] = {}
        head = "leiden_exact_k" if sc_tag == "paul15" else "leiden_estimated_k"
        for m in ("REALM", "static", "DiffMap", "LapEigen", "PCA"):
            if m == "REALM":
                res = run_realm_cpp(X, None, omega=0.0, seed=29, n_jobs=8)
                if "trajectory" in res:
                    e0 = float(res["trajectory"][0]["energy"])
                    for tr in res["trajectory"]:
                        traj_rows.append({
                            "cohort": sc_tag,
                            "iter": int(tr["iter"]),
                            "energy": float(tr["energy"]),
                            "rel_energy": float(tr["energy"] / max(abs(e0), 1e-12)),
                            "cg_rel_residual": float(tr["max_cg_rel_residual"]),
                        })
            elif m == "static":
                res = run_realm_cpp(X, None, omega=0.0, seed=29, n_jobs=8, update_edges=False, update_basis=False, use_macro=False)
            elif m == "DiffMap":
                res = run_diffusion_maps(X, None, omega=0.0, seed=29)
            elif m == "LapEigen":
                res = run_laplacian_eigenmaps(X, None, coupled=False, omega=0.0, seed=29)
            else:
                res = run_pca_baseline(X, d=20, seed=29)
            Z = res["Z"]
            yp, _ = cluster_embedding(Z, mode=head, n_clusters=n_sc if head == "leiden_exact_k" else None, seed=29)
            cm = compute_classification_metrics(y_str, yp, thin_fraction_threshold=0.12)
            um = umap.UMAP(n_neighbors=15, min_dist=0.3, random_state=29).fit_transform(Z)
            sc_npz[f"{sc_tag}__{m}__umap"] = um.astype(np.float32)
            sc_meta[f"{sc_tag}__metrics"][m] = {"ari": float(cm["ari"]), "macro_f1": float(cm["macro_f1"]), "nmi": float(cm["nmi"])}
        print(f"DONE_SCRNA {sc_tag} ({time.perf_counter() - t0:.1f}s)", flush=True)

    np.savez_compressed(out_dir / "gallery_spatial.npz", **sp_npz)
    (out_dir / "gallery_spatial_meta.json").write_text(json.dumps(sp_meta, indent=2))
    np.savez_compressed(out_dir / "scrna_all_umaps.npz", **sc_npz)
    (out_dir / "scrna_all_umaps_meta.json").write_text(json.dumps(sc_meta, indent=2))
    pd.DataFrame(traj_rows).to_csv(out_dir / "convergence_trajectories.tsv", sep="\t", index=False)
    print(f"ALL_VIZ_GALLERY_DONE in {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
