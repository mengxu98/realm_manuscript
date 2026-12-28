import time
from typing import Dict
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

from baselines.spatial_linear import run_graphpca
from sparse_graph import build_symmetric_knn_affinity, normalized_laplacian


def run_denoise_regraph_2step(
    X: np.ndarray,
    coords: np.ndarray,
    lam: float = 2.0,
    k_spat: int = 6,
    k_expr: int = 15,
    omega: float = 0.5,
    d: int = 20,
    seed: int = 11,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    step1 = run_graphpca(
        X, coords, lam=lam, k_spat=k_spat, d=min(30, X.shape[1]), seed=seed
    )
    Z0 = step1["Z"]
    A_expr_new = build_symmetric_knn_affinity(Z0, k=k_expr)
    A_spat = build_symmetric_knn_affinity(coords, k=k_spat)
    L_mix = (1.0 - omega) * normalized_laplacian(
        A_expr_new
    ) + omega * normalized_laplacian(A_spat)
    n = L_mix.shape[0]
    rng = np.random.default_rng(seed)
    S = (sparse.eye(n, format="csr", dtype=np.float64) - L_mix).tocsr()
    mu, vecs = eigsh(
        S,
        k=min(d + 2, n - 2),
        which="LA",
        v0=rng.standard_normal(n),
        tol=1e-5,
        maxiter=2000,
    )
    vals = 1.0 - mu
    order = np.argsort(vals)
    vals = vals[order]
    vecs = vecs[:, order]
    non_triv = np.where(vals > 1e-8)[0]
    chosen = (
        non_triv[:d] if len(non_triv) >= d else np.arange(1, min(d + 1, vecs.shape[1]))
    )
    U = vecs[:, chosen]
    norms = np.linalg.norm(U, axis=1, keepdims=True)
    Z = U / np.where(norms > 1e-12, norms, 1.0)
    return {
        "Z": np.asarray(Z, dtype=np.float64),
        "wall_seconds": time.perf_counter() - t0,
    }


def run_adaptive_spectral_clr(
    X: np.ndarray,
    coords: np.ndarray,
    k_spat: int = 6,
    k_expr: int = 15,
    omega: float = 0.5,
    d: int = 20,
    n_iters: int = 5,
    eta: float = 1.0,
    seed: int = 11,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    Xc = X - np.mean(X, axis=0, keepdims=True)
    from sklearn.utils.extmath import randomized_svd

    u0, s0, _ = randomized_svd(
        Xc,
        n_components=min(30, X.shape[0] - 1, X.shape[1]),
        n_iter=4,
        random_state=seed,
    )
    Z_pca = u0 * s0[None, :]
    A_expr = build_symmetric_knn_affinity(Z_pca, k=k_expr)
    if coords is not None:
        A_spat = build_symmetric_knn_affinity(coords, k=k_spat)
        A0 = ((1.0 - omega) * A_expr + omega * A_spat).tocsr()
    else:
        A0 = A_expr.tocsr()
    A0.eliminate_zeros()
    coo = A0.tocoo()
    rows = coo.row.astype(np.int64)
    cols = coo.col.astype(np.int64)
    w0 = np.maximum(coo.data.astype(np.float64), 1e-8)
    n = A0.shape[0]

    A_cur = A0.copy()
    rng = np.random.default_rng(seed)
    U = None
    for _ in range(n_iters):
        L = normalized_laplacian(A_cur)
        S = (sparse.eye(n, format="csr", dtype=np.float64) - L).tocsr()
        mu, vecs = eigsh(
            S,
            k=min(d + 2, n - 2),
            which="LA",
            v0=rng.standard_normal(n),
            tol=1e-5,
            maxiter=2000,
        )
        vals = 1.0 - mu
        order = np.argsort(vals)
        vals = vals[order]
        vecs = vecs[:, order]
        non_triv = np.where(vals > 1e-8)[0]
        chosen = (
            non_triv[:d]
            if len(non_triv) >= d
            else np.arange(1, min(d + 1, vecs.shape[1]))
        )
        U = vecs[:, chosen]
        u_norms = np.linalg.norm(U, axis=1, keepdims=True)
        U_norm = U / np.where(u_norms > 1e-12, u_norms, 1.0)
        diff2 = np.sum((U_norm[rows] - U_norm[cols]) ** 2, axis=1)
        scale = float(np.median(diff2[diff2 > 0])) if np.any(diff2 > 0) else 1.0
        scale = max(scale, 1e-8)
        raw_w = w0 * np.exp(-diff2 / (eta * scale))
        raw_w = np.maximum(raw_w, 1e-8)
        A_tmp = sparse.csr_matrix((raw_w, (rows, cols)), shape=(n, n))
        row_sums = np.asarray(A_tmp.sum(axis=1)).ravel()
        inv_rs = np.where(row_sums > 1e-12, 1.0 / row_sums, 0.0)
        A_row = sparse.diags(inv_rs) @ A_tmp
        A_cur = (0.5 * (A_row + A_row.T)).tocsr()

    u_norms = np.linalg.norm(U, axis=1, keepdims=True)
    Z = U / np.where(u_norms > 1e-12, u_norms, 1.0)
    return {
        "Z": np.asarray(Z, dtype=np.float64),
        "wall_seconds": time.perf_counter() - t0,
    }
