import time
from typing import Dict
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh
from sklearn.utils.extmath import randomized_svd

from sparse_graph import build_symmetric_knn_affinity, normalized_laplacian


def _safe_bottom_eigenvectors(L: sparse.csr_matrix, d: int, seed: int) -> np.ndarray:
    n = L.shape[0]
    k_req = min(d + 2, n - 2)
    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(n)
    S = (sparse.eye(n, format="csr", dtype=np.float64) - L).tocsr()
    mu, vecs = eigsh(S, k=k_req, which="LA", v0=v0, tol=1e-5, maxiter=2000)
    vals = 1.0 - mu
    order = np.argsort(vals)
    vals = vals[order]
    vecs = vecs[:, order]
    non_trivial = np.where(vals > 1e-8)[0]
    if len(non_trivial) >= d:
        chosen = non_trivial[:d]
    else:
        chosen = np.arange(1, min(d + 1, vecs.shape[1]))
    return np.asarray(vecs[:, chosen], dtype=np.float64)


def run_pca_baseline(X: np.ndarray, d: int = 20, seed: int = 11) -> Dict[str, object]:
    t0 = time.perf_counter()
    Xc = X - np.mean(X, axis=0, keepdims=True)
    U, S, _ = randomized_svd(
        Xc, n_components=min(d, X.shape[0] - 1, X.shape[1]), n_iter=4, random_state=seed
    )
    Z = U * S[None, :]
    return {"Z": Z, "wall_seconds": time.perf_counter() - t0}


def run_laplacian_eigenmaps(
    X: np.ndarray,
    coords: np.ndarray,
    coupled: bool = True,
    k_spat: int = 6,
    k_expr: int = 15,
    omega: float = 0.5,
    d: int = 20,
    seed: int = 11,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    pca_out = run_pca_baseline(X, d=min(30, X.shape[1]), seed=seed)
    A_expr = build_symmetric_knn_affinity(pca_out["Z"], k=k_expr)
    L_expr = normalized_laplacian(A_expr)
    if coupled and coords is not None:
        A_spat = build_symmetric_knn_affinity(coords, k=k_spat)
        L_spat = normalized_laplacian(A_spat)
        L = (1.0 - omega) * L_expr + omega * L_spat
    else:
        L = L_expr
    Z = _safe_bottom_eigenvectors(L, d=d, seed=seed)
    return {"Z": Z, "wall_seconds": time.perf_counter() - t0}


def run_spectral_clustering_embedding(
    X: np.ndarray,
    coords: np.ndarray,
    k_spat: int = 6,
    k_expr: int = 15,
    omega: float = 0.5,
    d: int = 20,
    seed: int = 11,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    le = run_laplacian_eigenmaps(
        X,
        coords,
        coupled=True,
        k_spat=k_spat,
        k_expr=k_expr,
        omega=omega,
        d=d,
        seed=seed,
    )
    U = le["Z"]
    norms = np.linalg.norm(U, axis=1, keepdims=True)
    Z = U / np.where(norms > 1e-12, norms, 1.0)
    return {"Z": Z, "wall_seconds": time.perf_counter() - t0}


def run_diffusion_maps(
    X: np.ndarray,
    coords: np.ndarray,
    k_spat: int = 6,
    k_expr: int = 15,
    omega: float = 0.5,
    alpha: float = 0.5,
    tau: int = 3,
    d: int = 20,
    seed: int = 11,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    pca_out = run_pca_baseline(X, d=min(30, X.shape[1]), seed=seed)
    A_expr = build_symmetric_knn_affinity(pca_out["Z"], k=k_expr)
    if coords is not None:
        A_spat = build_symmetric_knn_affinity(coords, k=k_spat)
        W = (1.0 - omega) * A_expr + omega * A_spat
    else:
        W = A_expr
    deg = np.asarray(W.sum(axis=1)).ravel()
    q_inv = np.where(deg > 1e-12, deg ** (-alpha), 0.0)
    D_q = sparse.diags(q_inv)
    K_alpha = (D_q @ W @ D_q).tocsr()
    deg_a = np.asarray(K_alpha.sum(axis=1)).ravel()
    inv_sqrt = np.where(deg_a > 1e-12, 1.0 / np.sqrt(np.maximum(deg_a, 1e-12)), 0.0)
    D_is = sparse.diags(inv_sqrt)
    M = (D_is @ K_alpha @ D_is).tocsr()
    k_req = min(d + 2, M.shape[0] - 2)
    rng = np.random.default_rng(seed)
    vals, vecs = eigsh(
        M,
        k=k_req,
        which="LA",
        v0=rng.standard_normal(M.shape[0]),
        tol=1e-5,
        maxiter=2000,
    )
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    psi = (D_is @ vecs)[:, 1 : d + 1]
    lam_pow = np.maximum(vals[1 : d + 1], 0.0) ** tau
    Z = psi * lam_pow[None, :]
    return {
        "Z": np.asarray(Z, dtype=np.float64),
        "wall_seconds": time.perf_counter() - t0,
    }
