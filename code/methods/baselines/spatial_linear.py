import time
from typing import Dict
import numpy as np
from scipy import sparse
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.extmath import randomized_svd

from sparse_graph import (
    build_symmetric_knn_affinity,
    normalized_laplacian,
    solve_graph_filtered_basis,
)


def run_graphpca(
    X: np.ndarray,
    coords: np.ndarray,
    lam: float = 2.0,
    k_spat: int = 6,
    d: int = 20,
    seed: int = 11,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    Xc = X - np.mean(X, axis=0, keepdims=True)
    A_spat = build_symmetric_knn_affinity(coords, k=k_spat)
    L_spat = normalized_laplacian(A_spat)
    sol = solve_graph_filtered_basis(
        Xc, L_spat, lam=lam, gamma=0.0, d=d, cg_tol=1e-6, seed=seed
    )
    return {
        "Z": sol["Z"],
        "W_g": sol["W_g"],
        "max_cg_rel_residual": sol["max_cg_rel_residual"],
        "wall_seconds": time.perf_counter() - t0,
    }


def run_banksy(
    X: np.ndarray,
    coords: np.ndarray,
    lam_m: float = 0.8,
    k_geom: int = 15,
    d: int = 20,
    seed: int = 11,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    X_arr = np.asarray(X, dtype=np.float64)
    mu = np.mean(X_arr, axis=0, keepdims=True)
    sd = np.std(X_arr, axis=0, keepdims=True)
    X_z = (X_arr - mu) / np.where(sd > 1e-8, sd, 1.0)

    n = X_z.shape[0]
    k_eff = min(k_geom, max(2, n - 1))
    nn = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean").fit(coords)
    dists, indices = nn.kneighbors(coords)
    d_nbr = dists[:, 1:]
    idx_nbr = indices[:, 1:]
    sigma = float(np.median(d_nbr[d_nbr > 0])) if np.any(d_nbr > 0) else 1.0
    sigma = max(sigma, 1e-8)

    w_raw = np.exp(-((d_nbr / sigma) ** 2))
    w_norm = w_raw / (np.sum(w_raw, axis=1, keepdims=True) + 1e-12)
    rows = np.repeat(np.arange(n, dtype=np.int64), k_eff)
    cols = idx_nbr.reshape(-1).astype(np.int64)
    W_mean = sparse.csr_matrix((w_norm.reshape(-1), (rows, cols)), shape=(n, n))
    M_nbr = W_mean @ X_z

    dx = coords[cols, 0] - coords[rows, 0]
    dy = coords[cols, 1] - coords[rows, 1]
    theta = np.arctan2(dy, dx)
    W_cos = sparse.csr_matrix(
        ((w_norm.reshape(-1) * np.cos(theta)), (rows, cols)), shape=(n, n)
    )
    W_sin = sparse.csr_matrix(
        ((w_norm.reshape(-1) * np.sin(theta)), (rows, cols)), shape=(n, n)
    )
    G_cos = W_cos @ X_z
    G_sin = W_sin @ X_z
    G_mag = np.sqrt(G_cos * G_cos + G_sin * G_sin)

    w_self = np.sqrt(max(1.0 - lam_m, 1e-6))
    w_nbr = np.sqrt(0.7 * lam_m)
    w_grad = np.sqrt(0.3 * lam_m)
    X_aug = np.hstack([w_self * X_z, w_nbr * M_nbr, w_grad * G_mag])
    U, S, _ = randomized_svd(
        X_aug, n_components=min(d, n - 1, X_aug.shape[1]), n_iter=4, random_state=seed
    )
    Z = U * S[None, :]
    return {"Z": Z, "wall_seconds": time.perf_counter() - t0}
