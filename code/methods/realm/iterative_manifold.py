import time
from typing import Dict, List, Optional, Tuple
import igraph as ig
import leidenalg
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.extmath import randomized_svd

from realm.sparse_solver import (
    _solve_spd_batch,
    build_symmetric_knn_affinity,
    normalized_commutator_probe,
    normalized_laplacian,
)


def _row_normalize_csr(A: sparse.csr_matrix) -> sparse.csr_matrix:
    row_sum = np.asarray(A.sum(axis=1)).ravel()
    inv = np.where(row_sum > 1e-12, 1.0 / row_sum, 0.0)
    return (sparse.diags(inv) @ A).tocsr()


def _symmetrize_positive(A: sparse.csr_matrix, floor: float = 1e-8) -> sparse.csr_matrix:
    S = (0.5 * (A + A.T)).tocsr()
    S.data = np.maximum(S.data, floor)
    return S


def _unnorm_laplacian(A: sparse.csr_matrix) -> sparse.csr_matrix:
    deg = np.asarray(A.sum(axis=1)).ravel()
    return (sparse.diags(deg) - A).tocsr()


def _polar_orthonormal(M: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(M, full_matrices=False)
    return u @ vt


def _build_modality_graphs(
    X_unit: np.ndarray,
    coords: Optional[np.ndarray],
    k_spat: int = 6,
    k_expr: int = 15,
    omega: float = 0.6,
    seed: int = 11,
) -> Dict[str, object]:
    n, g = X_unit.shape
    d_pca = min(30, n - 1, g)
    u0, s0, vt0 = randomized_svd(X_unit, n_components=d_pca, n_iter=4, random_state=seed)
    Z_pca = u0 * s0[None, :]
    Ae0 = _symmetrize_positive(_row_normalize_csr(build_symmetric_knn_affinity(Z_pca, k=k_expr)))
    ce = Ae0.tocoo()
    re = ce.row.astype(np.int64)
    ce_col = ce.col.astype(np.int64)
    we0 = np.maximum(ce.data.astype(np.float64), 1e-8)

    if coords is not None and omega > 0.0:
        As0 = _symmetrize_positive(_row_normalize_csr(build_symmetric_knn_affinity(coords, k=k_spat)))
        cs = As0.tocoo()
        rs = cs.row.astype(np.int64)
        cs_col = cs.col.astype(np.int64)
        ws0 = np.maximum(cs.data.astype(np.float64), 1e-8)
    else:
        As0 = None
        rs = np.empty(0, dtype=np.int64)
        cs_col = np.empty(0, dtype=np.int64)
        ws0 = np.empty(0, dtype=np.float64)

    return {
        "vt0": vt0,
        "Ae0": Ae0,
        "re": re,
        "ce": ce_col,
        "we0": we0,
        "As0": As0,
        "rs": rs,
        "cs": cs_col,
        "ws0": ws0,
    }


def _unsupervised_macro_init(Z: np.ndarray, resolution: float = 1.5, seed: int = 11) -> np.ndarray:
    n = Z.shape[0]
    k = min(15, max(2, n - 1))
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(Z)
    dists, indices = nn.kneighbors(Z)
    sigma = float(np.median(dists[:, 1:])) + 1e-12
    edge_weights: Dict[Tuple[int, int], float] = {}
    for i in range(n):
        for pos in range(1, k + 1):
            j = int(indices[i, pos])
            if i == j:
                continue
            w = float(np.exp(-((dists[i, pos] / sigma) ** 2)))
            key = (i, j) if i < j else (j, i)
            edge_weights[key] = 0.5 * (edge_weights[key] + w) if key in edge_weights else w
    g = ig.Graph(n=n, edges=list(edge_weights.keys()), directed=False)
    g.es["weight"] = list(edge_weights.values())
    part = leidenalg.find_partition(
        g,
        leidenalg.RBConfigurationVertexPartition,
        weights="weight",
        resolution_parameter=float(resolution),
        seed=int(seed),
    )
    labels = np.asarray(part.membership, dtype=np.int64)
    uniques = np.unique(labels)
    if len(uniques) < 2:
        rng = np.random.default_rng(seed)
        labels = rng.integers(0, 2, size=n, dtype=np.int64)
        uniques = np.unique(labels)
    P = np.full((n, len(uniques)), 1e-4 / max(1, len(uniques)), dtype=np.float64)
    for idx_c, c in enumerate(uniques):
        P[labels == c, idx_c] += 1.0
    P = P / np.sum(P, axis=1, keepdims=True)
    return P


def _update_macro_state(
    Z: np.ndarray,
    P_prev: np.ndarray,
    gamma: float,
    tau_p: float,
    macro_mode: str = "subspace",
    subspace_rank: int = 3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n, d = Z.shape
    k = P_prev.shape[1]
    weights = np.sum(P_prev, axis=0) + 1e-12
    M = (P_prev.T @ Z) / weights[:, None]

    if macro_mode == "subspace":
        dists2 = np.empty((n, k), dtype=np.float64)
        projs = []
        for c in range(k):
            w_c = np.maximum(P_prev[:, c], 0.0)
            mu_c = M[c]
            Zc = Z - mu_c[None, :]
            cov = (Zc * w_c[:, None]).T @ Zc
            _, evecs = np.linalg.eigh(cov)
            r_eff = min(subspace_rank, d - 1, max(1, int(np.sum(w_c > 0.05)) - 1))
            V_c = evecs[:, -r_eff:]
            proj_c = mu_c[None, :] + (Zc @ V_c) @ V_c.T
            projs.append(proj_c)
            dists2[:, c] = np.sum((Z - proj_c) ** 2, axis=1)
        logits = -(gamma / max(tau_p, 1e-10)) * dists2
        logits = logits - np.max(logits, axis=1, keepdims=True)
        exp_l = np.exp(logits)
        P_new = exp_l / (np.sum(exp_l, axis=1, keepdims=True) + 1e-12)
        R_target = np.zeros((n, d), dtype=np.float64)
        for c in range(k):
            R_target += P_new[:, c : c + 1] * projs[c]
        return P_new, M, R_target, dists2

    dists2 = np.sum((Z[:, None, :] - M[None, :, :]) ** 2, axis=2)
    logits = -(gamma / max(tau_p, 1e-10)) * dists2
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(logits)
    P_new = exp_l / (np.sum(exp_l, axis=1, keepdims=True) + 1e-12)
    weights_new = np.sum(P_new, axis=0) + 1e-12
    M_new = (P_new.T @ Z) / weights_new[:, None]
    R_target = P_new @ M_new
    return P_new, M_new, R_target, dists2


def _gibbs_modality_update(
    n: int,
    rows: np.ndarray,
    cols: np.ndarray,
    w0: np.ndarray,
    cost: np.ndarray,
    eta: float,
) -> sparse.csr_matrix:
    log_w = np.log(np.maximum(w0, 1e-12)) - cost / max(float(eta), 1e-8)
    row_max = np.full(n, -1e30, dtype=np.float64)
    np.maximum.at(row_max, rows, log_w)
    exp_w = np.exp(np.clip(log_w - row_max[rows], -40.0, 0.0))
    row_sum = np.zeros(n, dtype=np.float64)
    np.add.at(row_sum, rows, exp_w)
    w_dir = np.maximum(exp_w / np.maximum(row_sum[rows], 1e-12), 1e-8)
    A_dir = sparse.csr_matrix((w_dir, (rows, cols)), shape=(n, n))
    return _symmetrize_positive(A_dir)


def _hard_prune_modality(
    n: int,
    rows: np.ndarray,
    cols: np.ndarray,
    w0: np.ndarray,
    d2: np.ndarray,
    keep_quantile: float = 0.70,
) -> sparse.csr_matrix:
    thr = float(np.quantile(d2, keep_quantile))
    w_new = np.where(d2 <= thr, w0, 0.0)
    A_cand = sparse.csr_matrix((w_new, (rows, cols)), shape=(n, n))
    A_cand.eliminate_zeros()
    return (0.5 * (A_cand + A_cand.T)).tocsr()


def _min_pos_eigenvalue(L: sparse.csr_matrix, seed: int) -> float:
    n = L.shape[0]
    S = (sparse.eye(n, format="csr", dtype=np.float64) - L).tocsr()
    rng = np.random.default_rng(seed)
    mu, _ = eigsh(S, k=min(4, n - 2), which="LA", v0=rng.standard_normal(n), tol=1e-4, maxiter=1000)
    vals = np.sort(1.0 - mu)
    pos = vals[vals > 1e-7]
    return float(pos[0]) if len(pos) > 0 else 0.0


def run_iterative_manifold(
    X: np.ndarray,
    coords: Optional[np.ndarray],
    variant: str = "A4_FullClosedLoop",
    d: int = 20,
    k_spat: int = 6,
    k_expr: int = 15,
    omega: float = 0.6,
    lam: float = 3.5,
    gamma: float = 0.08,
    beta: float = 0.5,
    tilde_eta_s: float = 3.0,
    tilde_eta_e: float = 1.5,
    tilde_tau: float = 0.5,
    macro_resolution: float = 1.5,
    subspace_rank: int = 3,
    max_iters: int = 8,
    energy_tol: float = 1e-4,
    subspace_tol: float = 1e-3,
    cg_tol: float = 1e-6,
    compute_commutator: bool = False,
    warm_start: bool = True,
    commutator_mu: float = 0.0,
    seed: int = 11,
    return_edge_history: bool = False,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    X_arr = np.asarray(X, dtype=np.float64)
    n, g = X_arr.shape
    d_eff = min(int(d), n - 1, g)
    Xc = X_arr - np.mean(X_arr, axis=0, keepdims=True)
    rms = float(np.sqrt(np.mean(np.sum(Xc * Xc, axis=1)))) + 1e-12
    X_unit = Xc / rms
    x_norm2 = float(np.sum(X_unit * X_unit))

    has_spatial = coords is not None and float(omega) > 0.0
    omega_eff = float(omega) if has_spatial else 0.0
    mod = _build_modality_graphs(X_unit, coords, k_spat=k_spat, k_expr=k_expr, omega=omega_eff, seed=seed)
    Ae0, re, ce_col, we0 = mod["Ae0"], mod["re"], mod["ce"], mod["we0"]
    As0, rs, cs_col, ws0 = mod["As0"], mod["rs"], mod["cs"], mod["ws0"]

    update_edges = variant in ("A1_EdgeOnly", "A1_EdgeBasis", "A3_HardPruneNoDamp", "A4_PrototypeMacro", "A4_FullClosedLoop")
    update_basis = variant in ("A1_EdgeBasis", "A2_MacroOnly", "A4_PrototypeMacro", "A4_FullClosedLoop")
    use_macro = variant in ("A2_MacroOnly", "A4_PrototypeMacro", "A4_FullClosedLoop")
    hard_prune = variant == "A3_HardPruneNoDamp"
    macro_mode = "prototype" if variant == "A4_PrototypeMacro" else "subspace"
    n_rounds = 1 if variant == "A0_OpenLoop" else int(max_iters)
    gamma_eff = float(gamma) if use_macro else 0.0

    Ae_cur = Ae0.copy()
    As_cur = As0.copy() if has_spatial else None
    A_cur = ((1.0 - omega_eff) * Ae_cur + omega_eff * As_cur).tocsr() if has_spatial else Ae_cur.copy()
    A0 = A_cur.copy()
    L_cur = normalized_laplacian(A_cur)

    W_g = mod["vt0"][:d_eff].T
    H0 = sparse.eye(n, format="csr", dtype=np.float64) + float(lam) * L_cur
    XWg0 = X_unit @ W_g
    Z_cur, res0, cg_it0 = _solve_spd_batch(H0, XWg0, tol=cg_tol, maxiter=300)
    W_g = _polar_orthonormal(X_unit.T @ Z_cur)
    XWg_cur = X_unit @ W_g
    Z_cur, res1, cg_it1 = _solve_spd_batch(H0, XWg_cur, tol=cg_tol, maxiter=300, x0=Z_cur if warm_start else None)
    total_cg_iters = int(cg_it0 + cg_it1)

    deg0 = np.asarray(A_cur.sum(axis=1)).ravel()
    Zd0 = Z_cur / np.sqrt(np.maximum(deg0, 1e-12))[:, None]
    d2_e0 = np.sum((Zd0[re] - Zd0[ce_col]) ** 2, axis=1)
    eta_e = max(float(tilde_eta_e) * float(np.median(0.5 * float(lam) * d2_e0)), 1e-6)
    if has_spatial:
        d2_s0 = np.sum((Zd0[rs] - Zd0[cs_col]) ** 2, axis=1)
        eta_s = max(float(tilde_eta_s) * float(np.median(0.5 * float(lam) * d2_s0)), 1e-6)
    else:
        eta_s = 1.0

    b_e = float(beta) * eta_e if (use_macro and update_edges and not hard_prune) else 0.0
    b_s = float(beta) * eta_s if (use_macro and update_edges and not hard_prune and has_spatial) else 0.0

    P_cur: Optional[np.ndarray] = None
    R_cur: Optional[np.ndarray] = None
    tau_p = 0.05
    if use_macro:
        P0 = _unsupervised_macro_init(Z_cur, resolution=macro_resolution, seed=seed)
        _, _, _, d2_m0 = _update_macro_state(
            Z_cur, P0, gamma=gamma_eff, tau_p=1.0, macro_mode=macro_mode, subspace_rank=subspace_rank
        )
        d2_gap = np.partition(d2_m0, 1, axis=1)[:, 1] - np.min(d2_m0, axis=1)
        tau_p = max(float(tilde_tau) * gamma_eff * float(np.median(d2_gap) + 1e-6), 1e-6)
        P_cur, _, R_cur, _ = _update_macro_state(
            Z_cur, P0, gamma=gamma_eff, tau_p=tau_p, macro_mode=macro_mode, subspace_rank=subspace_rank
        )

    def _edge_terms(Z: np.ndarray, As_m: Optional[sparse.csr_matrix], Ae_m: sparse.csr_matrix, P: Optional[np.ndarray]) -> float:
        Am = ((1.0 - omega_eff) * Ae_m + omega_eff * As_m).tocsr() if (has_spatial and As_m is not None) else Ae_m
        Lm = normalized_laplacian(Am)
        sm = float(lam * np.sum(Z * (Lm @ Z)))
        we = np.maximum(np.asarray(Ae_m[re, ce_col]).ravel(), 1e-12)
        kl = float((1.0 - omega_eff) * eta_e * np.sum(we * np.log(we / we0) - we + we0))
        if has_spatial and As_m is not None:
            ws = np.maximum(np.asarray(As_m[rs, cs_col]).ravel(), 1e-12)
            kl += float(omega_eff * eta_s * np.sum(ws * np.log(ws / ws0) - ws + ws0))
        pc = 0.0
        if P is not None and b_e > 0.0:
            pc += float((1.0 - omega_eff) * b_e * np.sum(P * (_unnorm_laplacian(Ae_m) @ P)))
            if has_spatial and As_m is not None and b_s > 0.0:
                pc += float(omega_eff * b_s * np.sum(P * (_unnorm_laplacian(As_m) @ P)))
        return sm + kl + pc

    def _macro_terms(
        Z: np.ndarray,
        R: Optional[np.ndarray],
        P: Optional[np.ndarray],
        Ls_u: Optional[sparse.csr_matrix],
        Le_u: sparse.csr_matrix,
    ) -> float:
        if gamma_eff <= 0.0 or P is None or R is None:
            return 0.0
        Pc = np.clip(P, 1e-12, 1.0)
        mc = float(gamma_eff * np.sum((Z - R) ** 2) + tau_p * np.sum(Pc * np.log(Pc)))
        if b_e > 0.0:
            mc += float((1.0 - omega_eff) * b_e * np.sum(P * (Le_u @ P)))
            if has_spatial and Ls_u is not None and b_s > 0.0:
                mc += float(omega_eff * b_s * np.sum(P * (Ls_u @ P)))
        return mc

    def _full_energy(
        Z: np.ndarray,
        XWg: np.ndarray,
        As_m: Optional[sparse.csr_matrix],
        Ae_m: sparse.csr_matrix,
        P: Optional[np.ndarray],
        R: Optional[np.ndarray],
    ) -> float:
        recon = float(x_norm2 - 2.0 * np.sum(Z * XWg) + np.sum(Z * Z))
        e_edge = _edge_terms(Z, As_m, Ae_m, P)
        e_mac = 0.0
        if gamma_eff > 0.0 and P is not None and R is not None:
            Pc = np.clip(P, 1e-12, 1.0)
            e_mac = float(gamma_eff * np.sum((Z - R) ** 2) + tau_p * np.sum(Pc * np.log(Pc)))
        return recon + e_edge + e_mac

    energy_prev = _full_energy(Z_cur, XWg_cur, As_cur, Ae_cur, P_cur, R_cur)
    Q_prev, _ = np.linalg.qr(Z_cur - np.mean(Z_cur, axis=0, keepdims=True), mode="reduced")
    n_comp0, _ = connected_components(A_cur, directed=False)

    traj: List[Dict[str, float]] = [{
        "iter": 0,
        "energy": float(energy_prev),
        "rel_energy_drop": 0.0,
        "subspace_delta": 0.0,
        "n_components": int(n_comp0),
        "max_cg_rel_residual": float(max(res0, res1)),
        "cg_iters": int(cg_it0 + cg_it1),
    }]

    As_hist = [As_cur.copy()] if (return_edge_history and As_cur is not None) else []
    Ae_hist = [Ae_cur.copy()] if return_edge_history else []
    for it in range(1, n_rounds):
        As_next = As_cur
        Ae_next = Ae_cur
        iter_cg_iters = 0
        if update_edges:
            deg = np.asarray(A_cur.sum(axis=1)).ravel()
            Zd = Z_cur / np.sqrt(np.maximum(deg, 1e-12))[:, None]
            d2_e = np.sum((Zd[re] - Zd[ce_col]) ** 2, axis=1)
            if hard_prune:
                Ae_next = _hard_prune_modality(n, re, ce_col, we0, d2_e, keep_quantile=0.70)
                if has_spatial:
                    d2_s = np.sum((Zd[rs] - Zd[cs_col]) ** 2, axis=1)
                    As_next = _hard_prune_modality(n, rs, cs_col, ws0, d2_s, keep_quantile=0.70)
            else:
                ce_cost = 0.5 * float(lam) * d2_e
                if P_cur is not None and b_e > 0.0:
                    ce_cost = ce_cost + 0.5 * b_e * np.sum((P_cur[re] - P_cur[ce_col]) ** 2, axis=1)
                if has_spatial and As_cur is not None and float(commutator_mu) > 0.0:
                    Hs_c = sparse.eye(n, format="csr", dtype=np.float64) + float(lam) * normalized_laplacian(As_cur)
                    He_c = sparse.eye(n, format="csr", dtype=np.float64) + float(lam) * normalized_laplacian(Ae_cur)
                    Zs_c, _, it_cs = _solve_spd_batch(Hs_c, XWg_cur, tol=cg_tol, maxiter=300, x0=Z_cur if warm_start else None)
                    Ze_c, _, it_ce = _solve_spd_batch(He_c, XWg_cur, tol=cg_tol, maxiter=300, x0=Z_cur if warm_start else None)
                    iter_cg_iters += int(it_cs + it_ce)
                    ce_cost = ce_cost + 0.5 * float(commutator_mu) * float(lam) * np.sum((Zs_c[re] - Zs_c[ce_col]) ** 2, axis=1)
                else:
                    Ze_c = None
                Ae_cand = _gibbs_modality_update(n, re, ce_col, we0, ce_cost, eta_e)
                As_cand = None
                if has_spatial:
                    d2_s = np.sum((Zd[rs] - Zd[cs_col]) ** 2, axis=1)
                    cs_cost = 0.5 * float(lam) * d2_s
                    if P_cur is not None and b_s > 0.0:
                        cs_cost = cs_cost + 0.5 * b_s * np.sum((P_cur[rs] - P_cur[cs_col]) ** 2, axis=1)
                    if Ze_c is not None and float(commutator_mu) > 0.0:
                        cs_cost = cs_cost + 0.5 * float(commutator_mu) * float(lam) * np.sum((Ze_c[rs] - Ze_c[cs_col]) ** 2, axis=1)
                    As_cand = _gibbs_modality_update(n, rs, cs_col, ws0, cs_cost, eta_s)
                e0_edge = _edge_terms(Z_cur, As_cur, Ae_cur, P_cur)
                alpha = 1.0
                for _ in range(6):
                    Ae_try = _symmetrize_positive((1.0 - alpha) * Ae_cur + alpha * Ae_cand)
                    As_try = (
                        _symmetrize_positive((1.0 - alpha) * As_cur + alpha * As_cand)
                        if (has_spatial and As_cur is not None and As_cand is not None)
                        else None
                    )
                    if _edge_terms(Z_cur, As_try, Ae_try, P_cur) <= e0_edge + 1e-9:
                        Ae_next = Ae_try
                        As_next = As_try
                        break
                    alpha *= 0.5

        A_next = ((1.0 - omega_eff) * Ae_next + omega_eff * As_next).tocsr() if (has_spatial and As_next is not None) else Ae_next
        L_next = normalized_laplacian(A_next)
        H_next = (1.0 + gamma_eff) * sparse.eye(n, format="csr", dtype=np.float64) + float(lam) * L_next
        rhs = XWg_cur + (gamma_eff * R_cur if (use_macro and R_cur is not None) else 0.0)
        Z_next, res_a, it_a = _solve_spd_batch(H_next, rhs, tol=cg_tol, maxiter=300, x0=Z_cur if warm_start else None)
        iter_cg_iters += int(it_a)

        W_next = W_g
        XWg_next = XWg_cur
        res_b = res_a
        if update_basis:
            W_next = _polar_orthonormal(X_unit.T @ Z_next)
            XWg_next = X_unit @ W_next
            rhs2 = XWg_next + (gamma_eff * R_cur if (use_macro and R_cur is not None) else 0.0)
            Z_next, res_b, it_b = _solve_spd_batch(H_next, rhs2, tol=cg_tol, maxiter=300, x0=Z_next if warm_start else None)
            iter_cg_iters += int(it_b)
        total_cg_iters += int(iter_cg_iters)

        P_next = P_cur
        R_next = R_cur
        if use_macro and P_cur is not None:
            Le_u = _unnorm_laplacian(Ae_next)
            Ls_u = _unnorm_laplacian(As_next) if (has_spatial and As_next is not None) else None
            m0 = _macro_terms(Z_next, R_cur, P_cur, Ls_u, Le_u)
            P_cand, _, R_cand, _ = _update_macro_state(
                Z_next, P_cur, gamma=gamma_eff, tau_p=tau_p, macro_mode=macro_mode, subspace_rank=subspace_rank
            )
            alpha_p = 1.0
            for _ in range(6):
                P_try = (1.0 - alpha_p) * P_cur + alpha_p * P_cand
                R_try = (1.0 - alpha_p) * R_cur + alpha_p * R_cand
                if _macro_terms(Z_next, R_try, P_try, Ls_u, Le_u) <= m0 + 1e-9:
                    P_next = P_try
                    R_next = R_try
                    break
                alpha_p *= 0.5

        energy_now = _full_energy(Z_next, XWg_next, As_next, Ae_next, P_next, R_next)
        if not hard_prune and energy_now > energy_prev + 1e-8:
            As_next, Ae_next, A_next, L_next = As_cur, Ae_cur, A_cur, L_cur
            Z_next, W_next, XWg_next = Z_cur, W_g, XWg_cur
            P_next, R_next = P_cur, R_cur
            energy_now = energy_prev

        Q_now, _ = np.linalg.qr(Z_next - np.mean(Z_next, axis=0, keepdims=True), mode="reduced")
        cross_q = Q_now.T @ Q_prev
        sub_delta = float(np.sqrt(max(0.0, 1.0 - float(np.sum(cross_q * cross_q)) / float(d_eff))))
        rel_drop = float((energy_prev - energy_now) / (abs(energy_prev) + 1e-12))
        n_comp, _ = connected_components(A_next, directed=False)

        traj.append({
            "iter": int(it),
            "energy": float(energy_now),
            "rel_energy_drop": rel_drop,
            "subspace_delta": sub_delta,
            "n_components": int(n_comp),
            "max_cg_rel_residual": float(max(res_a, res_b)),
            "cg_iters": int(iter_cg_iters),
        })

        As_cur, Ae_cur, A_cur, L_cur = As_next, Ae_next, A_next, L_next
        if return_edge_history:
            if As_cur is not None:
                As_hist.append(As_cur.copy())
            Ae_hist.append(Ae_cur.copy())
        Z_cur, W_g, XWg_cur, P_cur, R_cur = Z_next, W_next, XWg_next, P_next, R_next
        energy_prev = energy_now
        Q_prev = Q_now

        if not hard_prune and abs(rel_drop) < energy_tol and sub_delta < subspace_tol:
            break

    min_eig = _min_pos_eigenvalue(L_cur, seed=seed)
    kappa_final = float("nan")
    kappa_subspace = float("nan")
    if compute_commutator and has_spatial and As_cur is not None and As_cur.nnz > 0 and Ae_cur.nnz > 0:
        Ls_f = normalized_laplacian(As_cur)
        Le_f = normalized_laplacian(Ae_cur)
        comm = normalized_commutator_probe(
            Ls_f,
            Le_f,
            lam_s=1.0,
            lam_e=1.0,
            n_probes=24,
            seed=seed,
            cg_tol=1e-5,
        )
        kappa_final = float(comm["kappa"])
        eye_n = sparse.eye(n, format="csr", dtype=np.float64)
        Hs_f = eye_n + Ls_f
        He_f = eye_n + Le_f
        Ts_Q, _, _ = _solve_spd_batch(Hs_f, Q_prev, tol=1e-5, maxiter=300)
        Te_Q, _, _ = _solve_spd_batch(He_f, Q_prev, tol=1e-5, maxiter=300)
        Ts_Te_Q, _, _ = _solve_spd_batch(Hs_f, Te_Q, tol=1e-5, maxiter=300)
        Te_Ts_Q, _, _ = _solve_spd_batch(He_f, Ts_Q, tol=1e-5, maxiter=300)
        den_sub = float(np.linalg.norm(Ts_Q, ord="fro") * np.linalg.norm(Te_Q, ord="fro")) + 1e-12
        kappa_subspace = float(np.linalg.norm(Ts_Te_Q - Te_Ts_Q, ord="fro") / den_sub)

    return {
        "Z": np.asarray(Z_cur, dtype=np.float64),
        "W_g": np.asarray(W_g, dtype=np.float64),
        "A_final": A_cur,
        "A_s_final": As_cur,
        "A_e_final": Ae_cur,
        "A_s_init": As0,
        "A_e_init": Ae0,
        "A_s_history": As_hist if return_edge_history else None,
        "A_e_history": Ae_hist if return_edge_history else None,
        "A_init": A0,
        "trajectory": traj,
        "n_iters_run": int(len(traj) - 1),
        "total_cg_iters": int(total_cg_iters),
        "max_cg_rel_residual": float(max(r["max_cg_rel_residual"] for r in traj)),
        "energy_init": float(traj[0]["energy"]),
        "energy_final": float(traj[-1]["energy"]),
        "energy_monotone": bool(all(traj[i]["energy"] <= traj[i - 1]["energy"] + 1e-8 for i in range(1, len(traj)))),
        "n_components_init": int(traj[0]["n_components"]),
        "n_components_final": int(traj[-1]["n_components"]),
        "min_pos_eigenvalue": float(min_eig),
        "kappa_final": kappa_final,
        "kappa_subspace": kappa_subspace,
        "wall_seconds": float(time.perf_counter() - t0),
    }


CLARIM_VARIANT_MAP = {
    "CLARIM": "A4_FullClosedLoop",
    "CLARIM-Raw": "A4_FullClosedLoop",
    "CLARIM-EdgeBasis": "A1_EdgeBasis",
    "CLARIM-Edge": "A1_EdgeOnly",
    "CLARIM-Macro": "A2_MacroOnly",
    "CLARIM-Open": "A0_OpenLoop",
    "CLARIM-HardPrune": "A3_HardPruneNoDamp",
}


def run_clarim(
    X: np.ndarray,
    coords: Optional[np.ndarray] = None,
    variant: str = "CLARIM",
    tilde_eta_s: float = 5.0,
    tilde_eta_e: float = 3.0,
    macro_resolution: float = 0.8,
    **kwargs,
) -> Dict[str, object]:
    internal_variant = CLARIM_VARIANT_MAP.get(variant, variant)
    return run_iterative_manifold(
        X=X,
        coords=coords,
        variant=internal_variant,
        tilde_eta_s=tilde_eta_s,
        tilde_eta_e=tilde_eta_e,
        macro_resolution=macro_resolution,
        **kwargs,
    )


def run_realm(
    X: np.ndarray,
    coords: Optional[np.ndarray] = None,
    tilde_eta_s: float = 5.0,
    tilde_eta_e: float = 3.0,
    macro_resolution: float = 0.8,
    backend: str = "cpp",
    **kwargs,
) -> Dict[str, object]:
    if backend == "cpp":
        from realm.realm_fast import run_realm_cpp

        return run_realm_cpp(
            X=X,
            coords=coords,
            tilde_eta_s=tilde_eta_s,
            tilde_eta_e=tilde_eta_e,
            macro_resolution=macro_resolution,
            **kwargs,
        )
    return run_iterative_manifold(
        X=X,
        coords=coords,
        variant="A4_FullClosedLoop",
        tilde_eta_s=tilde_eta_s,
        tilde_eta_e=tilde_eta_e,
        macro_resolution=macro_resolution,
        **kwargs,
    )
