import ctypes
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.utils.extmath import randomized_svd

import experimental as exp


def _ptr_f64(arr: Optional[np.ndarray]):
    if arr is None:
        return ctypes.POINTER(ctypes.c_double)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ptr_i64(arr: Optional[np.ndarray]):
    if arr is None:
        return ctypes.POINTER(ctypes.c_int64)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))


def _ptr_i32(arr: Optional[np.ndarray]):
    if arr is None:
        return ctypes.POINTER(ctypes.c_int32)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _fit_macro_subspaces_ext(
    Z: np.ndarray,
    P_prev: np.ndarray,
    lib: ctypes.CDLL,
    subspace_rank: int = 3,
    adaptive_rank: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
    n, d = Z.shape
    k = P_prev.shape[1]
    M = np.empty((k, d), dtype=np.float64)
    cov_flat = np.empty((k, d, d), dtype=np.float64)
    n_eff = np.empty(k, dtype=np.float64)
    n_act = np.empty(k, dtype=np.int32)
    lib.realm_macro_stats_csr_ext(
        n,
        d,
        k,
        _ptr_f64(Z),
        _ptr_f64(P_prev),
        ctypes.POINTER(ctypes.c_double)(),
        _ptr_f64(M),
        _ptr_f64(cov_flat),
        _ptr_f64(n_eff),
        _ptr_i32(n_act),
    )
    if int(subspace_rank) == 0:
        V_all = np.zeros((k, 1, d), dtype=np.float64)
        r_effs = np.zeros(k, dtype=np.int32)
        return M, np.ascontiguousarray(V_all, dtype=np.float64), r_effs, 1, n_eff
    r_max = min(int(subspace_rank), max(1, d - 1))
    V_all = np.zeros((k, r_max, d), dtype=np.float64)
    r_effs = np.empty(k, dtype=np.int32)
    for c in range(k):
        cov = 0.5 * (cov_flat[c] + cov_flat[c].T)
        _, evecs = np.linalg.eigh(cov)
        if adaptive_rank:
            r_eff = min(
                r_max, max(1, int(np.floor(float(n_eff[c]) / max(float(d), 1.0))))
            )
        else:
            r_eff = min(r_max, max(1, int(n_act[c]) - 1))
        r_effs[c] = r_eff
        V_all[c, :r_eff, :] = evecs[:, -r_eff:].T
    return M, np.ascontiguousarray(V_all, dtype=np.float64), r_effs, r_max, n_eff


def _eff_neighbors_csr(indptr: np.ndarray, w: np.ndarray) -> float:
    n = len(indptr) - 1
    d = np.add.reduceat(w, indptr[:-1])
    d2 = np.add.reduceat(w * w, indptr[:-1])
    return float(np.mean((d * d) / np.maximum(d2, 1e-30)))


def _sharpen_weights(
    indptr: np.ndarray,
    indices: np.ndarray,
    rev: np.ndarray,
    w0: np.ndarray,
    alpha: float,
) -> np.ndarray:
    n = len(indptr) - 1
    w_dir = np.empty_like(w0)
    log_w0 = np.log(np.maximum(w0, 1e-12))
    for i in range(n):
        s, e = indptr[i], indptr[i + 1]
        if s >= e:
            continue
        lw = alpha * log_w0[s:e]
        lw = np.clip(lw - np.max(lw), -40.0, 0.0)
        ev = np.exp(lw)
        ev /= max(float(np.sum(ev)), 1e-12)
        w_dir[s:e] = np.maximum(ev, 1e-8)
    return np.maximum(0.5 * (w_dir + w_dir[rev]), 1e-8)


def _match_neff_weights(
    indptr: np.ndarray,
    indices: np.ndarray,
    rev: np.ndarray,
    w0: np.ndarray,
    target_eff: float,
) -> Tuple[np.ndarray, float]:
    cur_eff = _eff_neighbors_csr(indptr, w0)
    if abs(cur_eff - target_eff) < 1e-4:
        return w0.copy(), 1.0
    lo, hi = 0.05, 1.0 if target_eff > cur_eff else 40.0
    if target_eff < cur_eff:
        lo, hi = 1.0, 40.0
        while (
            _eff_neighbors_csr(indptr, _sharpen_weights(indptr, indices, rev, w0, hi))
            > target_eff
            and hi < 500.0
        ):
            hi *= 2.0
    best_a = 1.0
    best_w = w0.copy()
    best_gap = abs(cur_eff - target_eff)
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        wm = _sharpen_weights(indptr, indices, rev, w0, mid)
        em = _eff_neighbors_csr(indptr, wm)
        gap = abs(em - target_eff)
        if gap < best_gap:
            best_gap = gap
            best_a = mid
            best_w = wm
        if gap < 1e-4:
            break
        if em > target_eff:
            lo = mid
        else:
            hi = mid
    return best_w, best_a


def run_realm_diagnostic(
    X: np.ndarray,
    coords: Optional[np.ndarray],
    d: int = 20,
    k_spat: int = 6,
    k_expr: int = 15,
    omega: float = 0.6,
    lam: float = 3.5,
    gamma: float = 0.08,
    beta: float = 0.5,
    tilde_eta_s: float = 5.0,
    tilde_eta_e: float = 3.0,
    tilde_tau: float = 0.5,
    macro_resolution: float = 0.8,
    subspace_rank: int = 3,
    adaptive_rank: bool = True,
    max_iters: int = 8,
    energy_tol: float = 1e-4,
    subspace_tol: float = 1e-3,
    cg_tol: float = 1e-6,
    seed: int = 11,
    update_edges: bool = True,
    update_basis: bool = True,
    use_macro: bool = True,
    proj_in_z: bool = True,
    single_cg_per_round: bool = True,
    n_jobs: int = 2,
    p_inner_steps: int = 5,
    return_edge_history: bool = False,
    return_z_history: bool = False,
    sharpen_target: Optional[Tuple[float, Optional[float]]] = None,
    hard_prune_keep: Optional[float] = None,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    lib = exp._load_realm_cpp_lib()
    lib.realm_set_num_threads(max(1, int(n_jobs)))
    n, g = X.shape
    d_eff = min(int(d), n - 1, g)
    X_unit, x_norm2 = exp._prepare_unit_matrix_f32(X, lib=lib, copy_x=True)
    has_spatial = coords is not None and float(omega) > 0.0
    omega_eff = float(omega) if has_spatial else 0.0
    gamma_eff = float(gamma) if use_macro else 0.0
    gamma_z_eff = gamma_eff if (use_macro and proj_in_z) else 0.0
    n_rounds = (
        int(max_iters)
        if (update_edges or update_basis or use_macro or hard_prune_keep is not None)
        else 1
    )

    d_pca = min(30, n - 1, g)
    u0, s0, vt0 = randomized_svd(
        X_unit, n_components=d_pca, n_iter=4, random_state=int(seed)
    )
    Z_pca = (u0 * s0[None, :]).astype(np.float64, copy=False)
    Ae0 = exp._build_sym_knn_fast(
        Z_pca,
        k=k_expr,
        use_kdtree=False,
        lib=lib,
        seed=seed,
        local_bandwidth=True,
        n_jobs=n_jobs,
    )
    e_indptr, e_indices, we0, e_rev = exp._compute_rev_indices(Ae0, lib)
    nnz_e = len(we0)

    if has_spatial:
        As0 = exp._build_sym_knn_fast(
            coords,
            k=k_spat,
            use_kdtree=True,
            lib=lib,
            seed=seed,
            local_bandwidth=True,
            n_jobs=n_jobs,
        )
        s_indptr, s_indices, ws0, s_rev = exp._compute_rev_indices(As0, lib)
        nnz_s = len(ws0)
    else:
        As0 = None
        s_indptr = s_indices = ws0 = s_rev = None
        nnz_s = 0

    sharp_alpha_e = 1.0
    sharp_alpha_s = 1.0
    we_cur = we0.copy()
    ws_cur = ws0.copy() if ws0 is not None else None
    if sharpen_target is not None:
        tgt_e, tgt_s = sharpen_target
        we_cur, sharp_alpha_e = _match_neff_weights(
            e_indptr, e_indices, e_rev, we0, float(tgt_e)
        )
        if (
            has_spatial
            and ws0 is not None
            and s_indptr is not None
            and s_indices is not None
            and s_rev is not None
            and tgt_s is not None
        ):
            ws_cur, sharp_alpha_s = _match_neff_weights(
                s_indptr, s_indices, s_rev, ws0, float(tgt_s)
            )

    u_indptr, u_indices, u_to_e, u_to_s = exp._build_union_mapping(
        n, e_indptr, e_indices, s_indptr, s_indices, lib
    )
    nnz_u = len(u_indices)
    we_cand = np.empty_like(we0)
    ws_cand = np.empty_like(ws0) if ws0 is not None else None
    we_try = np.empty_like(we0)
    ws_try = np.empty_like(ws0) if ws0 is not None else None
    wu_cur = np.empty(nnz_u, dtype=np.float64)
    wu_try = np.empty(nnz_u, dtype=np.float64)
    lib.realm_fuse_union_gather(
        nnz_u,
        _ptr_i64(u_to_e),
        _ptr_f64(we_cur),
        _ptr_i64(u_to_s),
        _ptr_f64(ws_cur),
        omega_eff,
        _ptr_f64(wu_cur),
    )

    pcg_r = np.empty((n, d_eff), dtype=np.float64)
    pcg_p = np.empty((n, d_eff), dtype=np.float64)
    pcg_q = np.empty((n, d_eff), dtype=np.float64)
    pcg_wnorm = np.empty(nnz_u, dtype=np.float64)
    cg_all_converged = True

    def _solve_cg(
        wu: np.ndarray, rhs: np.ndarray, g_c: float, x_init: Optional[np.ndarray]
    ) -> Tuple[np.ndarray, float, int]:
        nonlocal cg_all_converged
        Z_out = (
            np.ascontiguousarray(x_init.copy(), dtype=np.float64)
            if x_init is not None
            else np.zeros((n, d_eff), dtype=np.float64)
        )
        rhs_c = np.ascontiguousarray(rhs, dtype=np.float64)
        mres = ctypes.c_double(0.0)
        tits = ctypes.c_int32(0)
        rc = lib.realm_block_pcg_csr_ext2(
            n,
            d_eff,
            _ptr_i64(u_indptr),
            _ptr_i64(u_indices),
            _ptr_f64(wu),
            float(g_c),
            ctypes.POINTER(ctypes.c_double)(),
            float(lam),
            _ptr_f64(rhs_c),
            _ptr_f64(Z_out),
            float(cg_tol),
            300,
            ctypes.byref(mres),
            ctypes.byref(tits),
            0.0,
            ctypes.POINTER(ctypes.c_int64)(),
            ctypes.POINTER(ctypes.c_int64)(),
            ctypes.POINTER(ctypes.c_double)(),
            _ptr_f64(pcg_r),
            _ptr_f64(pcg_p),
            _ptr_f64(pcg_q),
            _ptr_f64(pcg_wnorm),
        )
        if rc != 0:
            cg_all_converged = False
        return Z_out, float(mres.value), int(tits.value)

    W_g = np.ascontiguousarray(vt0[:d_eff].T, dtype=np.float64)
    XWg0 = exp._mm_xw(X_unit, W_g)
    Z_cur, res0, cg_it0 = _solve_cg(wu_cur, XWg0, 0.0, None)
    W_g = exp._polar_orthonormal(exp._mm_xtz(X_unit, Z_cur))
    XWg_cur = exp._mm_xw(X_unit, W_g)
    total_cg_iters = int(cg_it0)

    Zd_buf = np.empty((n, d_eff), dtype=np.float64)
    lib.realm_degree_normalize_z(
        n,
        d_eff,
        _ptr_i64(u_indptr),
        _ptr_f64(wu_cur),
        _ptr_f64(Z_cur),
        _ptr_f64(Zd_buf),
        ctypes.POINTER(ctypes.c_double)(),
    )
    d2_e0 = np.empty(nnz_e, dtype=np.float64)
    lib.realm_edge_dist2_csr(
        n,
        d_eff,
        _ptr_i64(e_indptr),
        _ptr_i64(e_indices),
        _ptr_f64(Zd_buf),
        _ptr_f64(d2_e0),
    )
    eta_e = max(float(tilde_eta_e) * float(np.median(0.5 * float(lam) * d2_e0)), 1e-6)
    if has_spatial and s_indptr is not None and s_indices is not None:
        d2_s0 = np.empty(nnz_s, dtype=np.float64)
        lib.realm_edge_dist2_csr(
            n,
            d_eff,
            _ptr_i64(s_indptr),
            _ptr_i64(s_indices),
            _ptr_f64(Zd_buf),
            _ptr_f64(d2_s0),
        )
        eta_s = max(
            float(tilde_eta_s) * float(np.median(0.5 * float(lam) * d2_s0)), 1e-6
        )
    else:
        eta_s = 1.0

    b_e = float(beta) * eta_e if (use_macro and update_edges) else 0.0
    b_s = float(beta) * eta_s if (use_macro and update_edges and has_spatial) else 0.0

    P_cur = R_cur = M_cur = V_cur = r_effs_cur = n_eff_cur = None
    d2_buf = P_cand = P_try = R_buf = None
    r_max_cur = 1
    tau_p = 0.05
    k_mac = 0
    res_sum_cur = 0.0

    if use_macro:
        P0 = exp._unsupervised_macro_init_fast(
            Z_cur, resolution=macro_resolution, seed=seed, lib=lib
        )
        k_mac = int(P0.shape[1])
        M_cur, V_cur, r_effs_cur, r_max_cur, n_eff_cur = _fit_macro_subspaces_ext(
            Z_cur,
            P0,
            lib=lib,
            subspace_rank=subspace_rank,
            adaptive_rank=adaptive_rank,
        )
        d2_buf = np.empty((n, k_mac), dtype=np.float64)
        d2_gap = np.empty(n, dtype=np.float64)
        lib.realm_macro_eval_d2(
            n,
            d_eff,
            k_mac,
            r_max_cur,
            _ptr_f64(Z_cur),
            _ptr_f64(M_cur),
            _ptr_f64(V_cur),
            _ptr_i32(r_effs_cur),
            _ptr_f64(d2_buf),
            _ptr_f64(d2_gap),
        )
        tau_p = max(
            float(tilde_tau) * gamma_eff * float(np.median(d2_gap) + 1e-6), 1e-6
        )
        P_cur = np.empty((n, k_mac), dtype=np.float64)
        P_cand = np.empty((n, k_mac), dtype=np.float64)
        P_try = np.empty((n, k_mac), dtype=np.float64)
        lib.realm_macro_p_update_coupled(
            n,
            k_mac,
            _ptr_f64(d2_buf),
            _ptr_f64(P0),
            _ptr_i64(e_indptr),
            _ptr_i64(e_indices),
            _ptr_f64(we_cur),
            _ptr_i64(s_indptr),
            _ptr_i64(s_indices),
            _ptr_f64(ws_cur),
            omega_eff,
            gamma_eff,
            tau_p,
            b_e,
            b_s,
            int(p_inner_steps),
            _ptr_f64(P_cur),
        )
        R_cur = np.empty((n, d_eff), dtype=np.float64)
        R_buf = np.empty((n, d_eff), dtype=np.float64)
        res_sum_cur = float(
            lib.realm_macro_target_and_energy(
                n,
                d_eff,
                k_mac,
                r_max_cur,
                _ptr_f64(Z_cur),
                _ptr_f64(M_cur),
                _ptr_f64(V_cur),
                _ptr_i32(r_effs_cur),
                _ptr_f64(P_cur),
                _ptr_f64(R_cur),
            )
        )

    def _edge_energy(
        Z: np.ndarray,
        wu: np.ndarray,
        we: np.ndarray,
        ws: Optional[np.ndarray],
        P: Optional[np.ndarray],
    ) -> float:
        return float(
            lib.realm_edge_energy_csr(
                n,
                d_eff,
                k_mac,
                _ptr_i64(u_indptr),
                _ptr_i64(u_indices),
                _ptr_f64(wu),
                _ptr_i64(e_indptr),
                _ptr_i64(e_indices),
                _ptr_f64(we),
                _ptr_f64(we0),
                _ptr_i64(s_indptr),
                _ptr_i64(s_indices),
                _ptr_f64(ws),
                _ptr_f64(ws0),
                _ptr_f64(Z),
                _ptr_f64(P),
                omega_eff,
                float(lam),
                eta_e,
                eta_s,
                b_e,
                b_s,
            )
        )

    def _macro_energy(
        Z: np.ndarray,
        P: Optional[np.ndarray],
        M_s: Optional[np.ndarray],
        V_s: Optional[np.ndarray],
        re_s: Optional[np.ndarray],
        rm_s: int,
        precomputed_res_sum: Optional[float] = None,
    ) -> float:
        if (
            gamma_z_eff <= 0.0
            or P is None
            or M_s is None
            or V_s is None
            or re_s is None
        ):
            return 0.0
        if precomputed_res_sum is None:
            res_sum = float(
                lib.realm_macro_target_and_energy(
                    n,
                    d_eff,
                    k_mac,
                    rm_s,
                    _ptr_f64(Z),
                    _ptr_f64(M_s),
                    _ptr_f64(V_s),
                    _ptr_i32(re_s),
                    _ptr_f64(P),
                    ctypes.POINTER(ctypes.c_double)(),
                )
            )
        else:
            res_sum = precomputed_res_sum
        ent = float(lib.realm_p_entropy(n, k_mac, _ptr_f64(P)))
        return float(gamma_z_eff * res_sum + tau_p * ent)

    def _p_obj_from_d2(
        P: np.ndarray, we: np.ndarray, ws: Optional[np.ndarray]
    ) -> float:
        return float(
            lib.realm_macro_p_obj_from_d2(
                n,
                k_mac,
                _ptr_f64(d2_buf),
                _ptr_f64(P),
                _ptr_i64(e_indptr),
                _ptr_i64(e_indices),
                _ptr_f64(we),
                _ptr_i64(s_indptr),
                _ptr_i64(s_indices),
                _ptr_f64(ws),
                omega_eff,
                gamma_eff,
                tau_p,
                b_e,
                b_s,
            )
        )

    def _full_energy(
        Z: np.ndarray,
        XWg: np.ndarray,
        wu: np.ndarray,
        we: np.ndarray,
        ws: Optional[np.ndarray],
        P: Optional[np.ndarray],
        M_s: Optional[np.ndarray],
        V_s: Optional[np.ndarray],
        re_s: Optional[np.ndarray],
        rm_s: int,
        precomputed_res_sum: Optional[float] = None,
    ) -> Tuple[float, float]:
        recon = float(
            x_norm2 - 2.0 * np.einsum("ij,ij->", Z, XWg) + np.einsum("ij,ij->", Z, Z)
        )
        e_edge = _edge_energy(Z, wu, we, ws, P)
        e_mac = _macro_energy(
            Z, P, M_s, V_s, re_s, rm_s, precomputed_res_sum=precomputed_res_sum
        )
        return recon + e_edge + e_mac, e_edge

    def _count_comp(wu_arr: np.ndarray) -> int:
        A = sparse.csr_matrix((wu_arr.copy(), u_indices, u_indptr), shape=(n, n))
        A.data[A.data <= 0.0] = 0.0
        A.eliminate_zeros()
        return int(connected_components(A, directed=False)[0])

    def _hard_prune_step(
        indptr: np.ndarray,
        indices: np.ndarray,
        rev: np.ndarray,
        w_base: np.ndarray,
        Zd: np.ndarray,
        keep_frac: float,
    ) -> np.ndarray:
        nnz = len(w_base)
        d2 = np.empty(nnz, dtype=np.float64)
        lib.realm_edge_dist2_csr(
            n, d_eff, _ptr_i64(indptr), _ptr_i64(indices), _ptr_f64(Zd), _ptr_f64(d2)
        )
        thr = float(np.quantile(d2, keep_frac))
        w_dir = np.where(d2 <= thr, w_base, 0.0)
        return 0.5 * (w_dir + w_dir[rev])

    energy_prev, e_edge_cur = _full_energy(
        Z_cur,
        XWg_cur,
        wu_cur,
        we_cur,
        ws_cur,
        P_cur,
        M_cur,
        V_cur,
        r_effs_cur,
        r_max_cur,
        precomputed_res_sum=res_sum_cur if use_macro else None,
    )
    Q_prev, _ = np.linalg.qr(
        Z_cur - np.mean(Z_cur, axis=0, keepdims=True), mode="reduced"
    )
    n_comp0 = _count_comp(wu_cur)

    Ae_hist = (
        [
            sparse.csr_matrix(
                (we_cur.copy(), e_indices.copy(), e_indptr.copy()), shape=(n, n)
            )
        ]
        if return_edge_history
        else None
    )
    As_hist = (
        [
            sparse.csr_matrix(
                (ws_cur.copy(), s_indices.copy(), s_indptr.copy()), shape=(n, n)
            )
        ]
        if (return_edge_history and has_spatial and ws_cur is not None)
        else None
    )
    Z_hist = [Z_cur.copy()] if return_z_history else None

    traj: List[Dict[str, float]] = [
        {
            "iter": 0,
            "energy": float(energy_prev),
            "rel_energy_drop": 0.0,
            "subspace_delta": 0.0,
            "n_components": int(n_comp0),
            "max_cg_rel_residual": float(res0),
            "mean_rank": float(np.mean(r_effs_cur)) if r_effs_cur is not None else 0.0,
            "mean_neff_macro": float(np.mean(n_eff_cur))
            if n_eff_cur is not None
            else 0.0,
            "p_entropy": float(-lib.realm_p_entropy(n, k_mac, _ptr_f64(P_cur)) / n)
            if (use_macro and P_cur is not None)
            else 0.0,
            "proj_rel_shift": 0.0,
        }
    ]

    for it in range(1, n_rounds):
        we_next, ws_next, wu_next = we_cur, ws_cur, wu_cur
        edge_accepted_flag = False
        if hard_prune_keep is not None:
            lib.realm_degree_normalize_z(
                n,
                d_eff,
                _ptr_i64(u_indptr),
                _ptr_f64(wu_cur),
                _ptr_f64(Z_cur),
                _ptr_f64(Zd_buf),
                ctypes.POINTER(ctypes.c_double)(),
            )
            we_next = _hard_prune_step(
                e_indptr, e_indices, e_rev, we0, Zd_buf, float(hard_prune_keep)
            )
            if (
                has_spatial
                and ws0 is not None
                and s_indptr is not None
                and s_indices is not None
                and s_rev is not None
            ):
                ws_next = _hard_prune_step(
                    s_indptr, s_indices, s_rev, ws0, Zd_buf, float(hard_prune_keep)
                )
            lib.realm_fuse_union_gather(
                nnz_u,
                _ptr_i64(u_to_e),
                _ptr_f64(we_next),
                _ptr_i64(u_to_s),
                _ptr_f64(ws_next),
                omega_eff,
                _ptr_f64(wu_try),
            )
            wu_next = wu_try.copy()
        elif update_edges:
            lib.realm_degree_normalize_z(
                n,
                d_eff,
                _ptr_i64(u_indptr),
                _ptr_f64(wu_cur),
                _ptr_f64(Z_cur),
                _ptr_f64(Zd_buf),
                ctypes.POINTER(ctypes.c_double)(),
            )
            lib.realm_gibbs_update_csr(
                n,
                d_eff,
                k_mac,
                _ptr_i64(e_indptr),
                _ptr_i64(e_indices),
                _ptr_i64(e_rev),
                _ptr_f64(we0),
                _ptr_f64(Zd_buf),
                _ptr_f64(P_cur),
                float(lam),
                b_e,
                eta_e,
                _ptr_f64(we_cand),
            )
            if has_spatial and ws_cand is not None and s_indptr is not None:
                lib.realm_gibbs_update_csr(
                    n,
                    d_eff,
                    k_mac,
                    _ptr_i64(s_indptr),
                    _ptr_i64(s_indices),
                    _ptr_i64(s_rev),
                    _ptr_f64(ws0),
                    _ptr_f64(Zd_buf),
                    _ptr_f64(P_cur),
                    float(lam),
                    b_s,
                    eta_s,
                    _ptr_f64(ws_cand),
                )
            e0_edge = e_edge_cur
            alpha = 1.0
            for _ in range(6):
                lib.realm_blend_weights_csr(
                    nnz_e, _ptr_f64(we_cur), _ptr_f64(we_cand), alpha, _ptr_f64(we_try)
                )
                if (
                    has_spatial
                    and ws_cur is not None
                    and ws_cand is not None
                    and ws_try is not None
                ):
                    lib.realm_blend_weights_csr(
                        nnz_s,
                        _ptr_f64(ws_cur),
                        _ptr_f64(ws_cand),
                        alpha,
                        _ptr_f64(ws_try),
                    )
                lib.realm_fuse_union_gather(
                    nnz_u,
                    _ptr_i64(u_to_e),
                    _ptr_f64(we_try),
                    _ptr_i64(u_to_s),
                    _ptr_f64(ws_try),
                    omega_eff,
                    _ptr_f64(wu_try),
                )
                e_try_edge = _edge_energy(Z_cur, wu_try, we_try, ws_try, P_cur)
                if np.isfinite(e_try_edge) and e_try_edge <= e0_edge + 1e-9:
                    we_next = we_try
                    ws_next = ws_try if ws_try is not None else None
                    wu_next = wu_try
                    edge_accepted_flag = True
                    break
                alpha *= 0.5

        rhs = XWg_cur + (
            gamma_z_eff * R_cur
            if (use_macro and proj_in_z and R_cur is not None)
            else 0.0
        )
        Z_next, res_a, it_a = _solve_cg(wu_next, rhs, gamma_z_eff, Z_cur)
        total_cg_iters += it_a
        proj_rel = (
            float(
                np.linalg.norm(gamma_z_eff * R_cur) / (np.linalg.norm(XWg_cur) + 1e-12)
            )
            if (use_macro and proj_in_z and R_cur is not None)
            else 0.0
        )

        W_next, XWg_next = W_g, XWg_cur
        res_b = res_a
        if update_basis:
            W_next = exp._polar_orthonormal(exp._mm_xtz(X_unit, Z_next))
            XWg_next = exp._mm_xw(X_unit, W_next)
            if not single_cg_per_round:
                rhs2 = XWg_next + (
                    gamma_z_eff * R_cur
                    if (use_macro and proj_in_z and R_cur is not None)
                    else 0.0
                )
                Z_next, res_b, it_b = _solve_cg(wu_next, rhs2, gamma_z_eff, Z_next)
                total_cg_iters += it_b

        P_next, R_next = P_cur, R_cur
        M_next, V_next, r_effs_next, r_max_next, n_eff_next = (
            M_cur,
            V_cur,
            r_effs_cur,
            r_max_cur,
            n_eff_cur,
        )
        res_sum_next: Optional[float] = None
        p_src_tag = 0
        r_swapped_flag = False
        if (
            use_macro
            and P_cur is not None
            and d2_buf is not None
            and P_cand is not None
            and P_try is not None
            and R_buf is not None
        ):
            e_sub_old = float(
                lib.realm_macro_target_and_energy(
                    n,
                    d_eff,
                    k_mac,
                    r_max_cur,
                    _ptr_f64(Z_next),
                    _ptr_f64(M_cur),
                    _ptr_f64(V_cur),
                    _ptr_i32(r_effs_cur),
                    _ptr_f64(P_cur),
                    ctypes.POINTER(ctypes.c_double)(),
                )
            )
            M_cand, V_cand, re_cand, rm_cand, ne_cand = _fit_macro_subspaces_ext(
                Z_next,
                P_cur,
                lib=lib,
                subspace_rank=subspace_rank,
                adaptive_rank=adaptive_rank,
            )
            e_sub_check = float(
                lib.realm_macro_target_and_energy(
                    n,
                    d_eff,
                    k_mac,
                    rm_cand,
                    _ptr_f64(Z_next),
                    _ptr_f64(M_cand),
                    _ptr_f64(V_cand),
                    _ptr_i32(re_cand),
                    _ptr_f64(P_cur),
                    ctypes.POINTER(ctypes.c_double)(),
                )
            )
            if np.isfinite(e_sub_check) and e_sub_check <= e_sub_old + 1e-9:
                M_next, V_next, r_effs_next, r_max_next, n_eff_next = (
                    M_cand,
                    V_cand,
                    re_cand,
                    rm_cand,
                    ne_cand,
                )

            lib.realm_macro_eval_d2(
                n,
                d_eff,
                k_mac,
                r_max_next,
                _ptr_f64(Z_next),
                _ptr_f64(M_next),
                _ptr_f64(V_next),
                _ptr_i32(r_effs_next),
                _ptr_f64(d2_buf),
                ctypes.POINTER(ctypes.c_double)(),
            )
            e_mac_before = _p_obj_from_d2(P_cur, we_next, ws_next)
            lib.realm_macro_p_update_coupled(
                n,
                k_mac,
                _ptr_f64(d2_buf),
                _ptr_f64(P_cur),
                _ptr_i64(e_indptr),
                _ptr_i64(e_indices),
                _ptr_f64(we_next),
                _ptr_i64(s_indptr),
                _ptr_i64(s_indices),
                _ptr_f64(ws_next),
                omega_eff,
                gamma_eff,
                tau_p,
                b_e,
                b_s,
                int(p_inner_steps),
                _ptr_f64(P_cand),
            )
            e_mac_after = _p_obj_from_d2(P_cand, we_next, ws_next)
            if np.isfinite(e_mac_after) and e_mac_after <= e_mac_before + 1e-9:
                P_next = P_cand
                p_src_tag = 1
            else:
                alpha_p = 0.5
                for _ in range(5):
                    np.multiply(P_cur, 1.0 - alpha_p, out=P_try)
                    P_try += alpha_p * P_cand
                    e_try = _p_obj_from_d2(P_try, we_next, ws_next)
                    if np.isfinite(e_try) and e_try <= e_mac_before + 1e-9:
                        P_next = P_try
                        p_src_tag = 2
                        break
                    alpha_p *= 0.5

            res_sum_next = float(
                lib.realm_macro_target_and_energy(
                    n,
                    d_eff,
                    k_mac,
                    r_max_next,
                    _ptr_f64(Z_next),
                    _ptr_f64(M_next),
                    _ptr_f64(V_next),
                    _ptr_i32(r_effs_next),
                    _ptr_f64(P_next),
                    _ptr_f64(R_buf),
                )
            )
            R_next = R_buf
            r_swapped_flag = True

        if hard_prune_keep is not None:
            recon_hp = float(
                x_norm2
                - 2.0 * np.einsum("ij,ij->", Z_next, XWg_next)
                + np.einsum("ij,ij->", Z_next, Z_next)
            )
            A_hp = sparse.csr_matrix(
                (wu_next.copy(), u_indices, u_indptr), shape=(n, n)
            )
            deg_hp = np.asarray(A_hp.sum(axis=1)).ravel()
            inv_s_hp = np.where(
                deg_hp > 1e-12, 1.0 / np.sqrt(np.maximum(deg_hp, 1e-12)), 0.0
            )
            Zd_hp = Z_next * inv_s_hp[:, None]
            sm_hp = float(np.sum(Z_next * Z_next) - np.sum(Zd_hp * (A_hp @ Zd_hp)))
            energy_now = recon_hp + float(lam) * sm_hp
            e_edge_next = float(lam) * sm_hp
            we_cur = we_next
            ws_cur = ws_next
            wu_cur = wu_next
        else:
            energy_now, e_edge_next = _full_energy(
                Z_next,
                XWg_next,
                wu_next,
                we_next,
                ws_next,
                P_next,
                M_next,
                V_next,
                r_effs_next,
                r_max_next,
                precomputed_res_sum=res_sum_next,
            )
            enforce_global = not (use_macro and not proj_in_z)
            if enforce_global and (
                (not np.isfinite(energy_now)) or (energy_now > energy_prev + 1e-8)
            ):
                we_next, ws_next, wu_next = we_cur, ws_cur, wu_cur
                Z_next, W_next, XWg_next = Z_cur, W_g, XWg_cur
                P_next, R_next = P_cur, R_cur
                M_next, V_next, r_effs_next, r_max_next, n_eff_next = (
                    M_cur,
                    V_cur,
                    r_effs_cur,
                    r_max_cur,
                    n_eff_cur,
                )
                energy_now = energy_prev
                e_edge_next = e_edge_cur
            else:
                if edge_accepted_flag:
                    we_cur, we_try = we_try, we_cur
                    if ws_cur is not None and ws_try is not None:
                        ws_cur, ws_try = ws_try, ws_cur
                    wu_cur, wu_try = wu_try, wu_cur
                    we_next, ws_next, wu_next = we_cur, ws_cur, wu_cur
                if p_src_tag == 1 and P_cur is not None and P_cand is not None:
                    P_cur, P_cand = P_cand, P_cur
                    P_next = P_cur
                elif p_src_tag == 2 and P_cur is not None and P_try is not None:
                    P_cur, P_try = P_try, P_cur
                    P_next = P_cur
                if r_swapped_flag and R_cur is not None and R_buf is not None:
                    R_cur, R_buf = R_buf, R_cur
                    R_next = R_cur

        Q_now, _ = np.linalg.qr(
            Z_next - np.mean(Z_next, axis=0, keepdims=True), mode="reduced"
        )
        cross_q = Q_now.T @ Q_prev
        sub_delta = float(
            np.sqrt(max(0.0, 1.0 - float(np.sum(cross_q * cross_q)) / float(d_eff)))
        )
        rel_drop = float((energy_prev - energy_now) / (abs(energy_prev) + 1e-12))
        n_comp = _count_comp(wu_next) if hard_prune_keep is not None else n_comp0

        traj.append(
            {
                "iter": int(it),
                "energy": float(energy_now),
                "rel_energy_drop": rel_drop,
                "subspace_delta": sub_delta,
                "n_components": int(n_comp),
                "max_cg_rel_residual": float(max(res_a, res_b)),
                "mean_rank": float(np.mean(r_effs_next))
                if r_effs_next is not None
                else 0.0,
                "mean_neff_macro": float(np.mean(n_eff_next))
                if n_eff_next is not None
                else 0.0,
                "p_entropy": float(-lib.realm_p_entropy(n, k_mac, _ptr_f64(P_next)) / n)
                if (use_macro and P_next is not None)
                else 0.0,
                "proj_rel_shift": proj_rel,
            }
        )

        we_cur, ws_cur, wu_cur = we_next, ws_next, wu_next
        Z_cur, W_g, XWg_cur, P_cur, R_cur = Z_next, W_next, XWg_next, P_next, R_next
        M_cur, V_cur, r_effs_cur, r_max_cur, n_eff_cur = (
            M_next,
            V_next,
            r_effs_next,
            r_max_next,
            n_eff_next,
        )
        energy_prev = energy_now
        e_edge_cur = e_edge_next
        Q_prev = Q_now

        if Ae_hist is not None:
            Ae_hist.append(
                sparse.csr_matrix(
                    (we_cur.copy(), e_indices.copy(), e_indptr.copy()), shape=(n, n)
                )
            )
        if (
            As_hist is not None
            and ws_cur is not None
            and s_indices is not None
            and s_indptr is not None
        ):
            As_hist.append(
                sparse.csr_matrix(
                    (ws_cur.copy(), s_indices.copy(), s_indptr.copy()), shape=(n, n)
                )
            )
        if Z_hist is not None:
            Z_hist.append(Z_cur.copy())

        if (
            hard_prune_keep is None
            and abs(rel_drop) < energy_tol
            and sub_delta < subspace_tol
        ):
            break

    n_comp_final = _count_comp(wu_cur)
    traj[-1]["n_components"] = int(n_comp_final)
    Ae_final = sparse.csr_matrix(
        (we_cur.copy(), e_indices.copy(), e_indptr.copy()), shape=(n, n)
    )
    As_final = (
        sparse.csr_matrix(
            (ws_cur.copy(), s_indices.copy(), s_indptr.copy()), shape=(n, n)
        )
        if (has_spatial and ws_cur is not None)
        else None
    )

    return {
        "Z": Z_cur,
        "W_g": W_g,
        "Ae_final": Ae_final,
        "As_final": As_final,
        "A_e_history": Ae_hist,
        "A_s_history": As_hist,
        "Z_history": Z_hist,
        "trajectory": traj,
        "n_iters_run": int(len(traj) - 1),
        "total_cg_iters": int(total_cg_iters),
        "max_cg_rel_residual": float(max(r["max_cg_rel_residual"] for r in traj)),
        "cg_converged": bool(cg_all_converged),
        "energy_init": float(traj[0]["energy"]),
        "energy_final": float(traj[-1]["energy"]),
        "energy_monotone": bool(
            all(
                traj[i]["energy"] <= traj[i - 1]["energy"] + 1e-8
                for i in range(1, len(traj))
            )
        ),
        "n_components_init": int(n_comp0),
        "n_components_final": int(n_comp_final),
        "sharp_alpha_e": float(sharp_alpha_e),
        "sharp_alpha_s": float(sharp_alpha_s),
        "wall_seconds": float(time.perf_counter() - t0),
    }
