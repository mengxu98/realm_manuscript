import time
from typing import Dict, Optional, Tuple
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.extmath import randomized_svd


def build_symmetric_knn_affinity(
    features: np.ndarray,
    k: int = 10,
    metric: str = "euclidean",
    sigma: Optional[float] = None,
) -> sparse.csr_matrix:
    X = np.asarray(features, dtype=np.float64)
    n = X.shape[0]
    k_eff = min(int(k), max(1, n - 1))
    nn = NearestNeighbors(n_neighbors=k_eff + 1, metric=metric).fit(X)
    dists, indices = nn.kneighbors(X)
    d_nbr = dists[:, 1:]
    idx_nbr = indices[:, 1:]
    if sigma is None:
        pos = d_nbr[d_nbr > 0]
        sigma = float(np.median(pos)) if len(pos) > 0 else 1.0
    sigma = max(float(sigma), 1e-8)
    rows = np.repeat(np.arange(n, dtype=np.int64), k_eff)
    cols = idx_nbr.reshape(-1).astype(np.int64)
    vals = np.exp(-((d_nbr.reshape(-1) / sigma) ** 2))
    vals = np.maximum(vals, 1e-8)
    mask = rows != cols
    A = sparse.csr_matrix((vals[mask], (rows[mask], cols[mask])), shape=(n, n))
    A = 0.5 * (A + A.T)
    A.eliminate_zeros()
    return A.tocsr()


def normalized_laplacian(A: sparse.spmatrix) -> sparse.csr_matrix:
    A_csr = A.tocsr().astype(np.float64)
    n = A_csr.shape[0]
    deg = np.asarray(A_csr.sum(axis=1)).ravel()
    inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    D_inv = sparse.diags(inv_sqrt)
    L = sparse.eye(n, format="csr", dtype=np.float64) - D_inv @ A_csr @ D_inv
    return L.tocsr()


def _solve_spd_batch(
    H: sparse.csr_matrix,
    B: np.ndarray,
    tol: float = 1e-6,
    maxiter: int = 300,
    x0: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float, int]:
    n, m = B.shape
    X_out = np.empty((n, m), dtype=np.float64)
    max_rel_res = 0.0
    total_iters = 0
    diag = np.maximum(H.diagonal(), 1e-8)
    M_inv = sparse.diags(1.0 / diag)
    for col in range(m):
        iters = [0]

        def _cb(_xk: np.ndarray) -> None:
            iters[0] += 1

        init = x0[:, col] if x0 is not None else None
        sol, _info = cg(
            H, B[:, col], x0=init, rtol=tol, maxiter=maxiter, M=M_inv, callback=_cb
        )
        X_out[:, col] = sol
        total_iters += iters[0]
        denom = float(np.linalg.norm(B[:, col])) + 1e-12
        rel = float(np.linalg.norm(H @ sol - B[:, col]) / denom)
        if rel > max_rel_res:
            max_rel_res = rel
    return X_out, max_rel_res, total_iters


def solve_graph_filtered_basis(
    X: np.ndarray,
    L: sparse.spmatrix,
    lam: float = 1.0,
    gamma: float = 0.0,
    d: int = 20,
    rhs_macro: Optional[np.ndarray] = None,
    cg_tol: float = 1e-6,
    cg_maxiter: int = 300,
    seed: int = 11,
    warm_start_Z: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    X_arr = np.asarray(X, dtype=np.float64)
    n, g = X_arr.shape
    d_eff = min(int(d), n - 1, g)
    L_csr = L.tocsr().astype(np.float64)
    H = (1.0 + float(gamma)) * sparse.eye(n, format="csr", dtype=np.float64) + float(
        lam
    ) * L_csr
    _, _, vt = randomized_svd(
        X_arr, n_components=d_eff, n_iter=4, random_state=int(seed)
    )
    W_init = vt.T
    rhs = X_arr @ W_init
    if rhs_macro is not None and gamma > 0.0:
        rhs = rhs + float(gamma) * np.asarray(rhs_macro, dtype=np.float64)
    Z, max_rel_res, total_iters = _solve_spd_batch(
        H, rhs, tol=cg_tol, maxiter=cg_maxiter, x0=warm_start_Z
    )
    U_ref, S_ref, Vt_ref = randomized_svd(
        X_arr.T @ Z, n_components=d_eff, n_iter=3, random_state=int(seed)
    )
    W_g = U_ref @ Vt_ref
    elapsed = time.perf_counter() - t0
    return {
        "Z": Z,
        "W_g": W_g,
        "singular_values": S_ref,
        "max_cg_rel_residual": float(max_rel_res),
        "total_cg_iters": int(total_iters),
        "wall_seconds": float(elapsed),
    }


def normalized_commutator_probe(
    L_spat: sparse.spmatrix,
    L_expr: sparse.spmatrix,
    lam_s: float = 1.0,
    lam_e: float = 1.0,
    n_probes: int = 32,
    seed: int = 11,
    cg_tol: float = 1e-6,
    cg_maxiter: int = 300,
) -> Dict[str, float]:
    n = L_spat.shape[0]
    m = min(int(n_probes), n)
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((n, m))
    Omega, _ = np.linalg.qr(G, mode="reduced")
    eye = sparse.eye(n, format="csr", dtype=np.float64)
    H_s = eye + float(lam_s) * L_spat.tocsr().astype(np.float64)
    H_e = eye + float(lam_e) * L_expr.tocsr().astype(np.float64)
    Ts_Om, r1, _ = _solve_spd_batch(H_s, Omega, tol=cg_tol, maxiter=cg_maxiter)
    Te_Om, r2, _ = _solve_spd_batch(H_e, Omega, tol=cg_tol, maxiter=cg_maxiter)
    Ts_Te_Om, r3, _ = _solve_spd_batch(H_s, Te_Om, tol=cg_tol, maxiter=cg_maxiter)
    Te_Ts_Om, r4, _ = _solve_spd_batch(H_e, Ts_Om, tol=cg_tol, maxiter=cg_maxiter)
    num = float(np.linalg.norm(Ts_Te_Om - Te_Ts_Om, ord="fro"))
    den = (
        float(np.linalg.norm(Ts_Om, ord="fro") * np.linalg.norm(Te_Om, ord="fro"))
        + 1e-12
    )
    return {
        "kappa": float(num / den),
        "max_cg_rel_residual": float(max(r1, r2, r3, r4)),
    }
