from typing import Dict, Sequence
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

from eval.metrics import compute_frozen_graph_cross_boundary_ap
from realm.sparse_solver import (
    build_symmetric_knn_affinity,
    normalized_commutator_probe,
    normalized_laplacian,
)


def compute_subspace_alignment(Z: np.ndarray, y_true: Sequence) -> Dict[str, float]:
    Z_arr = np.asarray(Z, dtype=np.float64)
    Z_c = Z_arr - np.mean(Z_arr, axis=0, keepdims=True)
    Q_z, _ = np.linalg.qr(Z_c, mode="reduced")
    arr = np.asarray(y_true)
    uniques, inv = np.unique(arr, return_inverse=True)
    k = len(uniques)
    Y = np.zeros((len(inv), k), dtype=np.float64)
    Y[np.arange(len(inv)), inv] = 1.0
    Q_y, _ = np.linalg.qr(Y, mode="reduced")
    sv = np.linalg.svd(Q_z.T @ Q_y, compute_uv=False)
    sv = np.clip(sv, 0.0, 1.0)
    return {
        "subspace_mean_cos2": float(np.mean(sv ** 2)),
        "subspace_min_cos2": float(np.min(sv ** 2)),
        "subspace_leakage_1m_cos2": float(1.0 - np.mean(sv ** 2)),
    }


def compute_embedding_frozen_graph_diagnostics(
    Z: np.ndarray,
    y_true: Sequence,
    ref_adj: sparse.spmatrix,
    n_null: int = 100,
    seed: int = 11,
) -> Dict[str, float]:
    tri = sparse.triu(ref_adj.tocsr(), k=1).tocoo()
    u = tri.row.astype(np.int64)
    v = tri.col.astype(np.int64)
    Z_arr = np.asarray(Z, dtype=np.float64)
    norms = np.linalg.norm(Z_arr, axis=1, keepdims=True)
    Z_unit = Z_arr / np.where(norms > 1e-12, norms, 1.0)
    edge_dist = np.linalg.norm(Z_unit[u] - Z_unit[v], axis=1)
    ap_res = compute_frozen_graph_cross_boundary_ap(edge_dist, u, v, y_true, n_null=n_null, seed=seed)
    sub_res = compute_subspace_alignment(Z_arr, y_true)
    return {
        "frozen_ref_cross_boundary_ap": ap_res["ap_obs"],
        "frozen_ref_cross_boundary_ap_null_mean": ap_res["ap_null_mean"],
        "frozen_ref_cross_boundary_ap_delta": ap_res["ap_delta"],
        "frozen_ref_cross_edge_prevalence": ap_res["cross_edge_prevalence"],
        "subspace_mean_cos2": sub_res["subspace_mean_cos2"],
        "subspace_leakage_1m_cos2": sub_res["subspace_leakage_1m_cos2"],
    }


def diagnose_static_openloop_graphs(
    X_pca: np.ndarray,
    coords: np.ndarray,
    y_true: Sequence,
    k_spat: int = 6,
    k_expr: int = 15,
    seed: int = 11,
) -> Dict[str, float]:
    arr = np.asarray(y_true)
    _, inv = np.unique(arr, return_inverse=True)
    n_domains = int(len(np.unique(inv)))

    A_spat = build_symmetric_knn_affinity(coords, k=k_spat)
    A_expr = build_symmetric_knn_affinity(X_pca, k=k_expr)
    L_spat = normalized_laplacian(A_spat)
    L_expr = normalized_laplacian(A_expr)
    L_coupled = 0.5 * L_spat + 0.5 * L_expr

    tri_s = sparse.triu(A_spat, k=1).tocoo()
    tri_e = sparse.triu(A_expr, k=1).tocoo()
    cber_spat = float(np.mean(inv[tri_s.row] != inv[tri_s.col]))
    cber_expr = float(np.mean(inv[tri_e.row] != inv[tri_e.col]))

    rng = np.random.default_rng(seed)
    k_eig = min(max(n_domains + 3, 10), L_coupled.shape[0] - 2)
    S_coupled = (sparse.eye(L_coupled.shape[0], format="csr", dtype=np.float64) - L_coupled).tocsr()
    mu, _ = eigsh(S_coupled, k=k_eig, which="LA", v0=rng.standard_normal(L_coupled.shape[0]), tol=1e-5, maxiter=2000)
    vals = np.sort(1.0 - mu)
    non_triv = vals[vals > 1e-8]
    lam2 = float(non_triv[0]) if len(non_triv) >= 1 else float("nan")
    lam3 = float(non_triv[1]) if len(non_triv) >= 2 else float("nan")
    if len(vals) > n_domains and vals[n_domains] > 1e-8:
        rel_gap_k = float((vals[n_domains] - vals[n_domains - 1]) / vals[n_domains])
    else:
        rel_gap_k = float("nan")

    comm = normalized_commutator_probe(L_spat, L_expr, lam_s=1.0, lam_e=1.0, n_probes=24, seed=seed, cg_tol=1e-5)
    return {
        "n_obs": int(len(inv)),
        "n_domains": n_domains,
        "raw_spatial_cber": cber_spat,
        "raw_expr_cber": cber_expr,
        "coupled_lambda2": lam2,
        "coupled_lambda3": lam3,
        "coupled_rel_spectral_gap_at_K": rel_gap_k,
        "initial_commutator_kappa0": comm["kappa"],
    }
