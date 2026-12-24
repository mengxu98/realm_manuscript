import ctypes
import os
import platform
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import igraph as ig
import leidenalg
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.utils.extmath import randomized_svd


_LIB_CACHE: Optional[ctypes.CDLL] = None


def _find_realm_cpp_lib() -> Path:
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    lib_name = f"librealm_core{ext}"

    env_path = os.environ.get("REALM_LIB_PATH")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"REALM_LIB_PATH does not exist: {p}")

    # Search installed py-realm outside code/methods (avoid shadowing by local package dir)
    repo_root = Path(__file__).resolve().parents[3]
    candidates = [repo_root.parent / "py-realm" / "realm" / lib_name]
    local_methods = str((repo_root / "code" / "methods").resolve())
    for entry in sys.path:
        try:
            if not entry or str(Path(entry).resolve()) == local_methods:
                continue
        except OSError:
            continue
        candidates.append(Path(entry) / "realm" / lib_name)

    for cand in candidates:
        if cand.is_file():
            return cand

    raise FileNotFoundError(
        f"Could not find {lib_name}. Install py-realm "
        "(pip install git+https://github.com/mengxu98/py-realm.git) "
        "or set REALM_LIB_PATH to the compiled library."
    )


def _load_realm_cpp_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    lib_path = _find_realm_cpp_lib()
    lib = ctypes.CDLL(str(lib_path))

    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_f32_p = ctypes.POINTER(ctypes.c_float)

    lib.realm_has_openmp.argtypes = []
    lib.realm_has_openmp.restype = ctypes.c_int

    lib.realm_get_max_threads.argtypes = []
    lib.realm_get_max_threads.restype = ctypes.c_int

    lib.realm_set_num_threads.argtypes = [ctypes.c_int32]
    lib.realm_set_num_threads.restype = None

    lib.realm_f32_col_sum.argtypes = [ctypes.c_int64, ctypes.c_int64, c_f32_p, c_f64_p]
    lib.realm_f32_col_sum.restype = None

    lib.realm_f32_center_norm2.argtypes = [ctypes.c_int64, ctypes.c_int64, c_f32_p, c_f32_p]
    lib.realm_f32_center_norm2.restype = ctypes.c_double

    lib.realm_f32_scale_norm2.argtypes = [ctypes.c_int64, ctypes.c_int64, c_f32_p, ctypes.c_float]
    lib.realm_f32_scale_norm2.restype = ctypes.c_double

    lib.realm_compute_rev_indices_csr.argtypes = [ctypes.c_int64, c_i64_p, c_i64_p, c_i64_p]
    lib.realm_compute_rev_indices_csr.restype = None

    lib.realm_build_union_count_csr.argtypes = [ctypes.c_int64, c_i64_p, c_i64_p, c_i64_p, c_i64_p, c_i64_p]
    lib.realm_build_union_count_csr.restype = None

    lib.realm_build_union_fill_csr.argtypes = [
        ctypes.c_int64, c_i64_p, c_i64_p, c_i64_p, c_i64_p, c_i64_p, c_i64_p, c_i64_p, c_i64_p,
    ]
    lib.realm_build_union_fill_csr.restype = None

    lib.realm_fuse_union_gather.argtypes = [
        ctypes.c_int64, c_i64_p, c_f64_p, c_i64_p, c_f64_p, ctypes.c_double, c_f64_p,
    ]
    lib.realm_fuse_union_gather.restype = None

    lib.realm_edge_dist2_csr.argtypes = [ctypes.c_int64, ctypes.c_int64, c_i64_p, c_i64_p, c_f64_p, c_f64_p]
    lib.realm_edge_dist2_csr.restype = None

    lib.realm_degree_normalize_z.argtypes = [
        ctypes.c_int64, ctypes.c_int64, c_i64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p,
    ]
    lib.realm_degree_normalize_z.restype = None

    lib.realm_biharmonic_energy_csr.argtypes = [
        ctypes.c_int64, ctypes.c_int64, c_i64_p, c_i64_p, c_f64_p, c_f64_p,
    ]
    lib.realm_biharmonic_energy_csr.restype = ctypes.c_double

    lib.realm_block_pcg_csr.argtypes = [
        ctypes.c_int64, ctypes.c_int64, c_i64_p, c_i64_p, c_f64_p,
        ctypes.c_double, ctypes.c_double, c_f64_p, c_f64_p,
        ctypes.c_double, ctypes.c_int32, c_f64_p, c_i32_p,
    ]
    lib.realm_block_pcg_csr.restype = ctypes.c_int

    lib.realm_block_pcg_csr_ext.argtypes = [
        ctypes.c_int64, ctypes.c_int64, c_i64_p, c_i64_p, c_f64_p,
        ctypes.c_double, ctypes.c_double, c_f64_p, c_f64_p,
        ctypes.c_double, ctypes.c_int32, c_f64_p, c_i32_p,
        ctypes.c_double, c_i64_p, c_i64_p, c_f64_p,
    ]
    lib.realm_block_pcg_csr_ext.restype = ctypes.c_int

    lib.realm_block_pcg_csr_ext2.argtypes = [
        ctypes.c_int64, ctypes.c_int64, c_i64_p, c_i64_p, c_f64_p,
        ctypes.c_double, c_f64_p, ctypes.c_double, c_f64_p, c_f64_p,
        ctypes.c_double, ctypes.c_int32, c_f64_p, c_i32_p,
        ctypes.c_double, c_i64_p, c_i64_p, c_f64_p,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
    ]
    lib.realm_block_pcg_csr_ext2.restype = ctypes.c_int

    lib.realm_gibbs_update_csr.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        c_i64_p, c_i64_p, c_i64_p,
        c_f64_p, c_f64_p, c_f64_p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, c_f64_p,
    ]
    lib.realm_gibbs_update_csr.restype = None

    lib.realm_gibbs_update_csr_ext.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        c_i64_p, c_i64_p, c_i64_p,
        c_f64_p, c_f64_p, c_f64_p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
    ]
    lib.realm_gibbs_update_csr_ext.restype = None

    lib.realm_exact_edge_target_csr.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        c_i64_p, c_i64_p, c_f64_p,
        c_i64_p, c_i64_p, c_f64_p,
        c_f64_p, c_f64_p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, c_f64_p,
    ]
    lib.realm_exact_edge_target_csr.restype = None

    lib.realm_blend_weights_log_csr.argtypes = [ctypes.c_int64, c_f64_p, c_f64_p, ctypes.c_double, c_f64_p]
    lib.realm_blend_weights_log_csr.restype = None

    lib.realm_blend_weights_csr.argtypes = [ctypes.c_int64, c_f64_p, c_f64_p, ctypes.c_double, c_f64_p]
    lib.realm_blend_weights_csr.restype = None

    lib.realm_fuse_union_weights.argtypes = [
        ctypes.c_int64, ctypes.c_int64, c_i64_p, c_f64_p,
        ctypes.c_int64, c_i64_p, c_f64_p, ctypes.c_double, c_f64_p,
    ]
    lib.realm_fuse_union_weights.restype = None

    lib.realm_edge_energy_csr.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        c_i64_p, c_i64_p, c_f64_p,
        c_i64_p, c_i64_p, c_f64_p, c_f64_p,
        c_i64_p, c_i64_p, c_f64_p, c_f64_p,
        c_f64_p, c_f64_p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ]
    lib.realm_edge_energy_csr.restype = ctypes.c_double

    lib.realm_edge_energy_csr_ext.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        c_i64_p, c_i64_p, c_f64_p,
        c_i64_p, c_i64_p, c_f64_p, c_f64_p,
        c_i64_p, c_i64_p, c_f64_p, c_f64_p,
        c_f64_p, c_f64_p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        c_f64_p, c_f64_p,
    ]
    lib.realm_edge_energy_csr_ext.restype = ctypes.c_double

    lib.realm_macro_smoothness_csr.argtypes = [
        ctypes.c_int64, ctypes.c_int64, c_i64_p, c_i64_p, c_f64_p, c_f64_p,
    ]
    lib.realm_macro_smoothness_csr.restype = ctypes.c_double

    lib.realm_macro_p_obj_from_d2.argtypes = [
        ctypes.c_int64, ctypes.c_int64, c_f64_p, c_f64_p,
        c_i64_p, c_i64_p, c_f64_p,
        c_i64_p, c_i64_p, c_f64_p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ]
    lib.realm_macro_p_obj_from_d2.restype = ctypes.c_double

    lib.realm_macro_p_obj_from_d2_ext.argtypes = [
        ctypes.c_int64, ctypes.c_int64, c_f64_p, c_f64_p, c_f64_p,
        c_i64_p, c_i64_p, c_f64_p, c_f64_p,
        c_i64_p, c_i64_p, c_f64_p, c_f64_p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ]
    lib.realm_macro_p_obj_from_d2_ext.restype = ctypes.c_double

    lib.realm_macro_stats_csr.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_i32_p,
    ]
    lib.realm_macro_stats_csr.restype = None

    lib.realm_macro_stats_csr_ext.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_i32_p,
    ]
    lib.realm_macro_stats_csr_ext.restype = None

    lib.realm_macro_eval_d2.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        c_f64_p, c_f64_p, c_f64_p, c_i32_p, c_f64_p, c_f64_p,
    ]
    lib.realm_macro_eval_d2.restype = None

    lib.realm_macro_p_update_coupled.argtypes = [
        ctypes.c_int64, ctypes.c_int64, c_f64_p, c_f64_p,
        c_i64_p, c_i64_p, c_f64_p,
        c_i64_p, c_i64_p, c_f64_p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, c_f64_p,
    ]
    lib.realm_macro_p_update_coupled.restype = None

    lib.realm_macro_p_update_coupled_ext.argtypes = [
        ctypes.c_int64, ctypes.c_int64, c_f64_p, c_f64_p, c_f64_p,
        c_i64_p, c_i64_p, c_f64_p, c_f64_p,
        c_i64_p, c_i64_p, c_f64_p, c_f64_p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, c_f64_p,
    ]
    lib.realm_macro_p_update_coupled_ext.restype = None

    lib.realm_macro_target_and_energy.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        c_f64_p, c_f64_p, c_f64_p, c_i32_p, c_f64_p, c_f64_p,
    ]
    lib.realm_macro_target_and_energy.restype = ctypes.c_double

    lib.realm_macro_target_and_energy_ext.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        c_f64_p, c_f64_p, c_f64_p, c_i32_p, c_f64_p, c_f64_p, c_f64_p,
    ]
    lib.realm_macro_target_and_energy_ext.restype = ctypes.c_double

    lib.realm_topk_update_block.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int32, c_f32_p, c_f32_p, c_i64_p,
    ]
    lib.realm_topk_update_block.restype = None

    lib.realm_nndescent_knn.argtypes = [
        ctypes.c_int64, ctypes.c_int64, c_f32_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64, c_i64_p, c_f32_p,
    ]
    lib.realm_nndescent_knn.restype = None

    lib.realm_p_entropy.argtypes = [ctypes.c_int64, ctypes.c_int64, c_f64_p]
    lib.realm_p_entropy.restype = ctypes.c_double

    lib.realm_count_positive_components.argtypes = [ctypes.c_int64, c_i64_p, c_i64_p, c_f64_p]
    lib.realm_count_positive_components.restype = ctypes.c_int32

    lib.realm_knn_to_undirected_edges.argtypes = [
        ctypes.c_int64, ctypes.c_int32, c_i64_p, c_f64_p, ctypes.c_double, c_i64_p, c_f64_p,
    ]
    lib.realm_knn_to_undirected_edges.restype = ctypes.c_int64

    lib.realm_crossview_edge_gate_csr.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        c_i64_p, c_i64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
    ]
    lib.realm_crossview_edge_gate_csr.restype = None

    _LIB_CACHE = lib
    return lib


def _ptr_i64(arr: Optional[np.ndarray]) -> ctypes.POINTER(ctypes.c_int64):
    if arr is None:
        return ctypes.POINTER(ctypes.c_int64)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))


def _ptr_f64(arr: Optional[np.ndarray]) -> ctypes.POINTER(ctypes.c_double):
    if arr is None:
        return ctypes.POINTER(ctypes.c_double)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _ptr_i32(arr: Optional[np.ndarray]) -> ctypes.POINTER(ctypes.c_int32):
    if arr is None:
        return ctypes.POINTER(ctypes.c_int32)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _ptr_f32(arr: Optional[np.ndarray]) -> ctypes.POINTER(ctypes.c_float):
    if arr is None:
        return ctypes.POINTER(ctypes.c_float)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _exclude_self_kneighbors(dists: np.ndarray, indices: np.ndarray, k_eff: int) -> Tuple[np.ndarray, np.ndarray]:
    n = indices.shape[0]
    row_ids = np.arange(n, dtype=np.int64)[:, None]
    is_self = indices == row_ids
    has_self = np.any(is_self, axis=1)
    if np.all(has_self) and np.all(is_self[:, 0]):
        return dists[:, 1 : k_eff + 1], indices[:, 1 : k_eff + 1]
    out_d = np.empty((n, k_eff), dtype=np.float64)
    out_i = np.empty((n, k_eff), dtype=np.int64)
    for i in range(n):
        row_i = indices[i]
        row_d = dists[i]
        mask = row_i != i
        sel_i = row_i[mask][:k_eff]
        sel_d = row_d[mask][:k_eff]
        m = len(sel_i)
        out_i[i, :m] = sel_i
        out_d[i, :m] = sel_d
        if m < k_eff:
            out_i[i, m:] = sel_i[-1] if m > 0 else i
            out_d[i, m:] = sel_d[-1] if m > 0 else 0.0
    return out_d, out_i


def _exact_knn_tiled_cpp(X: np.ndarray, k_eff: int, lib: ctypes.CDLL) -> Tuple[np.ndarray, np.ndarray]:
    n = X.shape[0]
    Xf = np.ascontiguousarray(X, dtype=np.float32)
    norms2 = np.einsum("ij,ij->i", Xf, Xf)
    best_d2 = np.full((n, k_eff), np.float32(1e30), dtype=np.float32)
    best_idx = np.zeros((n, k_eff), dtype=np.int64)
    rb = 2048
    cb = 4096
    for i0 in range(0, n, rb):
        i1 = min(n, i0 + rb)
        Xb = Xf[i0:i1]
        nb = norms2[i0:i1, None]
        bd_slice = best_d2[i0:i1]
        bi_slice = best_idx[i0:i1]
        for j0 in range(0, n, cb):
            j1 = min(n, j0 + cb)
            dist2 = nb + norms2[None, j0:j1] - 2.0 * (Xb @ Xf[j0:j1].T)
            dist2 = np.ascontiguousarray(dist2, dtype=np.float32)
            lib.realm_topk_update_block(
                i1 - i0, j1 - j0, i0, j0, k_eff,
                _ptr_f32(dist2), _ptr_f32(bd_slice), _ptr_i64(bi_slice),
            )
    order = np.argsort(best_d2, axis=1)
    row_idx = np.arange(n)[:, None]
    sorted_d2 = np.maximum(best_d2[row_idx, order], 0.0)
    sorted_idx = best_idx[row_idx, order]
    return np.sqrt(sorted_d2, dtype=np.float64), sorted_idx


def _knn_highd_cpp(
    X: np.ndarray,
    k_eff: int,
    lib: ctypes.CDLL,
    seed: int = 11,
    exact_threshold: int = 30000,
) -> Tuple[np.ndarray, np.ndarray]:
    n, d = X.shape
    if n <= exact_threshold:
        return _exact_knn_tiled_cpp(X, k_eff, lib)
    Xf = np.ascontiguousarray(X, dtype=np.float32)
    out_idx = np.empty((n, k_eff), dtype=np.int64)
    out_dist = np.empty((n, k_eff), dtype=np.float32)
    lib.realm_nndescent_knn(
        n, d, _ptr_f32(Xf), int(k_eff), 8, int(seed) & 0xFFFFFFFFFFFFFFFF,
        _ptr_i64(out_idx), _ptr_f32(out_dist),
    )
    return out_dist.astype(np.float64), out_idx


def _build_sym_knn_fast(
    features: np.ndarray,
    k: int,
    use_kdtree: bool = False,
    lib: Optional[ctypes.CDLL] = None,
    seed: int = 11,
    local_bandwidth: bool = True,
    n_jobs: int = 8,
) -> sparse.csr_matrix:
    X = np.asarray(features, dtype=np.float64)
    n = X.shape[0]
    k_eff = min(int(k), max(1, n - 1))
    if use_kdtree:
        tree = cKDTree(X)
        q_k = min(k_eff + 4, n)
        dists, indices = tree.query(X, k=q_k, workers=max(1, int(n_jobs)))
        if q_k == 1:
            dists = dists[:, None]
            indices = indices[:, None]
        d_nbr, idx_nbr = _exclude_self_kneighbors(dists, indices.astype(np.int64), k_eff)
    else:
        assert lib is not None
        d_nbr, idx_nbr = _knn_highd_cpp(X, k_eff, lib=lib, seed=seed)

    rows = np.repeat(np.arange(n, dtype=np.int64), k_eff)
    cols = idx_nbr.reshape(-1).astype(np.int64)
    d_flat = d_nbr.reshape(-1)
    if local_bandwidth:
        pos_global = d_nbr[d_nbr > 0]
        g_med = max(float(np.median(pos_global)) if len(pos_global) > 0 else 1.0, 1e-8)
        k_loc = max(0, min(k_eff - 1, k_eff // 2))
        sigma_i = np.where(d_nbr[:, k_loc] > 1e-8, d_nbr[:, k_loc], g_med)
        denom = np.maximum(sigma_i[rows] * sigma_i[cols], 1e-16)
        vals = np.maximum(np.exp(-((d_flat * d_flat) / denom)), 1e-8)
    else:
        pos = d_nbr[d_nbr > 0]
        sigma = max(float(np.median(pos)) if len(pos) > 0 else 1.0, 1e-8)
        vals = np.maximum(np.exp(-((d_flat / sigma) ** 2)), 1e-8)

    mask = rows != cols
    A = sparse.csr_matrix((vals[mask], (rows[mask], cols[mask])), shape=(n, n))
    A = (0.5 * (A + A.T)).tocsr()
    A.eliminate_zeros()
    row_sum = np.asarray(A.sum(axis=1)).ravel()
    inv = np.where(row_sum > 1e-12, 1.0 / row_sum, 0.0)
    A = (sparse.diags(inv) @ A).tocsr()
    A = (0.5 * (A + A.T)).tocsr()
    A.data = np.maximum(A.data, 1e-8)
    A.sort_indices()
    return A


def _compute_rev_indices(A: sparse.csr_matrix, lib: ctypes.CDLL) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    A.sort_indices()
    indptr = np.ascontiguousarray(A.indptr, dtype=np.int64)
    indices = np.ascontiguousarray(A.indices, dtype=np.int64)
    data = np.ascontiguousarray(A.data, dtype=np.float64)
    n = A.shape[0]
    rev_idx = np.empty(len(indices), dtype=np.int64)
    lib.realm_compute_rev_indices_csr(n, _ptr_i64(indptr), _ptr_i64(indices), _ptr_i64(rev_idx))
    return indptr, indices, data, rev_idx


def _build_union_mapping(
    n: int,
    e_indptr: np.ndarray,
    e_indices: np.ndarray,
    s_indptr: Optional[np.ndarray],
    s_indices: Optional[np.ndarray],
    lib: ctypes.CDLL,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    if s_indptr is None or s_indices is None:
        return e_indptr.copy(), e_indices.copy(), np.arange(len(e_indices), dtype=np.int64), None
    u_indptr = np.empty(n + 1, dtype=np.int64)
    lib.realm_build_union_count_csr(
        n, _ptr_i64(e_indptr), _ptr_i64(e_indices),
        _ptr_i64(s_indptr), _ptr_i64(s_indices), _ptr_i64(u_indptr),
    )
    nnz_u = int(u_indptr[n])
    u_indices = np.empty(nnz_u, dtype=np.int64)
    u_to_e = np.empty(nnz_u, dtype=np.int64)
    u_to_s = np.empty(nnz_u, dtype=np.int64)
    lib.realm_build_union_fill_csr(
        n, _ptr_i64(e_indptr), _ptr_i64(e_indices),
        _ptr_i64(s_indptr), _ptr_i64(s_indices),
        _ptr_i64(u_indptr), _ptr_i64(u_indices), _ptr_i64(u_to_e), _ptr_i64(u_to_s),
    )
    return u_indptr, u_indices, u_to_e, u_to_s


def _count_positive_components(
    n: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    lib: Optional[ctypes.CDLL] = None,
) -> int:
    if lib is not None:
        return int(lib.realm_count_positive_components(n, _ptr_i64(indptr), _ptr_i64(indices), _ptr_f64(data)))
    A = sparse.csr_matrix((data.copy(), indices, indptr), shape=(n, n))
    A.eliminate_zeros()
    return int(connected_components(A, directed=False)[0])


def _prepare_unit_matrix_f32(
    X: np.ndarray,
    lib: ctypes.CDLL,
    copy_x: bool = True,
    chunk_rows: int = 8192,
) -> Tuple[np.ndarray, float]:
    n, g = X.shape
    if sparse.issparse(X):
        X_csr = X.tocsr()
        X_f32 = np.empty((n, g), dtype=np.float32)
        col_sum = np.zeros(g, dtype=np.float64)
        for i0 in range(0, n, chunk_rows):
            i1 = min(n, i0 + chunk_rows)
            blk = X_csr[i0:i1].toarray().astype(np.float32, copy=False)
            X_f32[i0:i1] = blk
            col_sum += np.sum(blk, axis=0, dtype=np.float64)
    else:
        if (not copy_x) and isinstance(X, np.ndarray) and X.dtype == np.float32 and X.flags["C_CONTIGUOUS"]:
            X_f32 = X
        else:
            X_f32 = np.array(X, dtype=np.float32, order="C", copy=True)
        col_sum = np.empty(g, dtype=np.float64)
        lib.realm_f32_col_sum(n, g, _ptr_f32(X_f32), _ptr_f64(col_sum))

    col_mean = np.ascontiguousarray(col_sum / float(n), dtype=np.float32)
    sq_sum = float(lib.realm_f32_center_norm2(n, g, _ptr_f32(X_f32), _ptr_f32(col_mean)))
    rms = float(np.sqrt(sq_sum / float(n))) + 1e-12
    inv_rms = float(np.float32(1.0 / rms))
    x_norm2 = float(lib.realm_f32_scale_norm2(n, g, _ptr_f32(X_f32), ctypes.c_float(inv_rms)))
    return X_f32, x_norm2


def _mm_xw(X_f32: np.ndarray, W_f64: np.ndarray, chunk_rows: int = 8192) -> np.ndarray:
    n = X_f32.shape[0]
    d = W_f64.shape[1]
    W_f32 = np.ascontiguousarray(W_f64, dtype=np.float32)
    out = np.empty((n, d), dtype=np.float64)
    for i0 in range(0, n, chunk_rows):
        i1 = min(n, i0 + chunk_rows)
        out[i0:i1] = X_f32[i0:i1] @ W_f32
    return out


def _mm_xtz(X_f32: np.ndarray, Z_f64: np.ndarray, chunk_rows: int = 8192) -> np.ndarray:
    n, g = X_f32.shape
    d = Z_f64.shape[1]
    out = np.zeros((g, d), dtype=np.float64)
    for i0 in range(0, n, chunk_rows):
        i1 = min(n, i0 + chunk_rows)
        z_blk = np.ascontiguousarray(Z_f64[i0:i1], dtype=np.float32)
        out += X_f32[i0:i1].T @ z_blk
    return out


def _unsupervised_macro_init_fast(Z: np.ndarray, resolution: float = 0.8, seed: int = 11, lib: Optional[ctypes.CDLL] = None) -> np.ndarray:
    n = Z.shape[0]
    k = min(15, max(2, n - 1))
    assert lib is not None
    d_nbr, idx_nbr = _knn_highd_cpp(Z, k, lib=lib, seed=seed)
    sigma = float(np.median(d_nbr)) + 1e-12
    idx_c = np.ascontiguousarray(idx_nbr, dtype=np.int64)
    d_c = np.ascontiguousarray(d_nbr, dtype=np.float64)
    edges_buf = np.empty((n * k, 2), dtype=np.int64)
    w_buf = np.empty(n * k, dtype=np.float64)
    m_edges = int(lib.realm_knn_to_undirected_edges(
        n, int(k), _ptr_i64(idx_c), _ptr_f64(d_c), sigma, _ptr_i64(edges_buf), _ptr_f64(w_buf),
    ))
    edges = edges_buf[:m_edges]
    w_exact = w_buf[:m_edges]
    g = ig.Graph(n=n, edges=edges, directed=False)
    g.es["weight"] = w_exact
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
        warnings.warn("Macro Leiden initialization returned <2 clusters; applying deterministic principal-axis median split.", RuntimeWarning)
        Zc = Z - np.mean(Z, axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(Zc, full_matrices=False)
        proj = Zc @ vt[0]
        med = float(np.median(proj))
        labels = (proj > med).astype(np.int64)
        uniques = np.unique(labels)
        if len(uniques) < 2:
            labels = (np.arange(n, dtype=np.int64) % 2)
            uniques = np.unique(labels)
    P = np.full((n, len(uniques)), 1e-4 / max(1, len(uniques)), dtype=np.float64)
    for idx_c_i, c in enumerate(uniques):
        P[labels == c, idx_c_i] += 1.0
    P /= np.sum(P, axis=1, keepdims=True)
    return np.ascontiguousarray(P, dtype=np.float64)


def _polar_orthonormal(M: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(M, full_matrices=False)
    return np.ascontiguousarray(u @ vt, dtype=np.float64)


def _split_gene_views(X_f32: np.ndarray, d_v: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    n, g = X_f32.shape
    rng = np.random.default_rng(int(seed) + 101)
    perm = rng.permutation(g)
    half = max(1, g // 2)
    g1 = perm[:half]
    g2 = perm[half:] if half < g else perm[:half]
    dv1 = min(int(d_v), len(g1), n - 1)
    dv2 = min(int(d_v), len(g2), n - 1)
    dv = max(1, min(dv1, dv2))
    u1, s1, _ = randomized_svd(X_f32[:, g1], n_components=dv, n_iter=2, random_state=int(seed) + 101)
    u2, s2, _ = randomized_svd(X_f32[:, g2], n_components=dv, n_iter=2, random_state=int(seed) + 202)
    F1 = np.ascontiguousarray((u1 * s1[None, :]).astype(np.float64, copy=False))
    F2 = np.ascontiguousarray((u2 * s2[None, :]).astype(np.float64, copy=False))
    return F1, F2


def _build_boundary_aware_rw(
    As0: sparse.csr_matrix,
    F_ref: np.ndarray,
    eps_s: float = 0.05,
    c_scale: float = 1.0,
) -> Tuple[sparse.csr_matrix, sparse.csr_matrix]:
    n = As0.shape[0]
    A = As0.tocsr()
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(A.indptr))
    cols = A.indices
    diff = F_ref[rows] - F_ref[cols]
    d2 = np.einsum("ij,ij->i", diff, diff)
    w_raw = A.data
    row_w = np.bincount(rows, weights=w_raw, minlength=n)
    row_wd = np.bincount(rows, weights=w_raw * d2, minlength=n)
    row_mean_d2 = row_wd / np.maximum(row_w, 1e-12)
    r_ij = d2 / np.maximum(row_mean_d2[rows], 1e-12)
    gate = float(eps_s) + (1.0 - float(eps_s)) * np.exp(-r_ij / max(float(c_scale), 1e-6))
    w_bar = np.maximum(w_raw * gate, 1e-12)
    A_bar = sparse.csr_matrix((w_bar, cols.copy(), A.indptr.copy()), shape=(n, n))
    deg = np.asarray(A_bar.sum(axis=1)).ravel()
    inv_d = np.where(deg > 1e-12, 1.0 / deg, 0.0)
    P_bar = (sparse.diags(inv_d) @ A_bar).tocsr()
    B_s = (0.5 * (sparse.eye(n, format="csr", dtype=np.float64) + P_bar)).tocsr()
    return P_bar, B_s


def _masked_pred_rel_mse(T: sparse.csr_matrix, F_tgt: np.ndarray, mask: np.ndarray) -> float:
    m_col = mask.astype(np.float64)
    denom = np.asarray(T @ m_col).ravel()
    num = T @ (F_tgt * m_col[:, None])
    eval_idx = (~mask) & (denom > 1e-8)
    if not np.any(eval_idx):
        return 1.0
    pred = num[eval_idx] / denom[eval_idx, None]
    tgt = F_tgt[eval_idx]
    err = float(np.sum((tgt - pred) ** 2))
    ref = float(np.sum((tgt - np.mean(tgt, axis=0, keepdims=True)) ** 2)) + 1e-12
    return err / ref


def _auto_spatial_diagnostics(
    Ae0: sparse.csr_matrix,
    As0: sparse.csr_matrix,
    F1: np.ndarray,
    F2: np.ndarray,
    seed: int,
) -> Dict[str, float]:
    n = Ae0.shape[0]
    rng = np.random.default_rng(int(seed) + 303)
    mask = rng.random(n) >= 0.5
    if not np.any(mask) or np.all(mask):
        mask = (np.arange(n) % 2) == 0

    def _row_norm(A: sparse.csr_matrix) -> sparse.csr_matrix:
        d = np.asarray(A.sum(axis=1)).ravel()
        return (sparse.diags(np.where(d > 1e-12, 1.0 / d, 0.0)) @ A).tocsr()

    Pe = _row_norm(Ae0)
    Ps1 = _row_norm(As0)

    def _one_dir(F_build: np.ndarray, F_eval: np.ndarray) -> Tuple[float, float, float, float, float]:
        P_bar, B_s = _build_boundary_aware_rw(As0, F_build)
        e_e = _masked_pred_rel_mse(Pe, F_eval, mask)
        e_s1 = _masked_pred_rel_mse(Ps1, F_eval, mask)
        e_b1 = _masked_pred_rel_mse(P_bar, F_eval, mask)
        m_col = mask.astype(np.float64)
        FM = F_eval * m_col[:, None]
        d1 = np.asarray(B_s @ m_col).ravel()
        f1 = B_s @ FM
        d2 = np.asarray(B_s @ d1).ravel()
        f2 = B_s @ f1
        d3 = np.asarray(B_s @ d2).ravel()
        f3 = B_s @ f2
        ev2 = (~mask) & (d2 > 1e-8)
        ev3 = (~mask) & (d3 > 1e-8)
        tgt2 = F_eval[ev2]
        e_b2 = float(np.sum((tgt2 - f2[ev2] / d2[ev2, None]) ** 2)) / (float(np.sum((tgt2 - np.mean(tgt2, axis=0, keepdims=True)) ** 2)) + 1e-12)
        tgt3 = F_eval[ev3]
        e_b3 = float(np.sum((tgt3 - f3[ev3] / d3[ev3, None]) ** 2)) / (float(np.sum((tgt3 - np.mean(tgt3, axis=0, keepdims=True)) ** 2)) + 1e-12)
        return e_e, e_s1, e_b1, e_b2, e_b3

    a = _one_dir(F1, F2)
    b = _one_dir(F2, F1)
    e_e, e_s1, e_b1, e_b2, e_b3 = [0.5 * (x + y) for x, y in zip(a, b)]
    spat_adv = (e_e - e_s1) / max(e_e, 1e-8)
    hop2_gain = (e_b1 - e_b2) / max(e_b1, 1e-8)
    hop3_gain = (e_b2 - e_b3) / max(e_b2, 1e-8)
    return {
        "e_e": float(e_e),
        "e_s1": float(e_s1),
        "e_b1": float(e_b1),
        "e_b2": float(e_b2),
        "e_b3": float(e_b3),
        "spat_adv": float(spat_adv),
        "hop2_gain": float(hop2_gain),
        "hop3_gain": float(hop3_gain),
    }


def _spectral_temper_z(Z: np.ndarray, alpha: float, clip_c: float = 2.5) -> np.ndarray:
    if alpha <= 0.0:
        return Z
    Zc = Z - np.mean(Z, axis=0, keepdims=True)
    rms_orig = float(np.linalg.norm(Zc))
    if rms_orig <= 1e-12:
        return Z
    cov = (Zc.T @ Zc) / max(float(Z.shape[0]), 1.0)
    cov = 0.5 * (cov + cov.T)
    evals, evecs = np.linalg.eigh(cov)
    pos = evals[evals > 1e-12]
    if len(pos) == 0:
        return Z
    med_v = float(np.median(pos))
    nu = 0.05 * med_v
    raw_scale = np.power((med_v + nu) / np.maximum(evals + nu, 1e-12), 0.5 * float(alpha))
    scale = np.clip(raw_scale, 1.0 / max(float(clip_c), 1.0), max(float(clip_c), 1.0))
    Z_out = (Zc @ evecs) * scale[None, :] @ evecs.T
    rms_new = float(np.linalg.norm(Z_out)) + 1e-12
    return np.ascontiguousarray(Z_out * (rms_orig / rms_new), dtype=np.float64)


def _fit_macro_subspaces_cpp(
    Z: np.ndarray,
    P_prev: np.ndarray,
    lib: ctypes.CDLL,
    subspace_rank: int = 3,
    adaptive_rank: bool = True,
    shrink_to_global: bool = False,
    rho_node: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
    n, d = Z.shape
    k = P_prev.shape[1]
    M = np.empty((k, d), dtype=np.float64)
    cov_flat = np.empty((k, d, d), dtype=np.float64)
    n_eff = np.empty(k, dtype=np.float64)
    n_act = np.empty(k, dtype=np.int32)
    lib.realm_macro_stats_csr_ext(
        n, d, k, _ptr_f64(Z), _ptr_f64(P_prev), _ptr_f64(rho_node),
        _ptr_f64(M), _ptr_f64(cov_flat), _ptr_f64(n_eff), _ptr_i32(n_act),
    )
    if int(subspace_rank) <= 0:
        V_all = np.zeros((k, 1, d), dtype=np.float64)
        r_effs = np.zeros(k, dtype=np.int32)
        return M, np.ascontiguousarray(V_all, dtype=np.float64), r_effs, 1, n_eff
    r_max = min(int(subspace_rank), max(1, d - 1))
    cov_global = None
    if shrink_to_global:
        Zc = Z - np.mean(Z, axis=0, keepdims=True)
        cov_global = (Zc.T @ Zc) / max(float(n), 1.0)

    V_all = np.zeros((k, r_max, d), dtype=np.float64)
    r_effs = np.empty(k, dtype=np.int32)
    for c in range(k):
        cov = cov_flat[c]
        if shrink_to_global and cov_global is not None:
            ne = float(n_eff[c])
            w_tot = float(np.sum(P_prev[:, c])) + 1e-12
            alpha_s = float(d) / (ne + float(d) + 1e-12)
            cov = (1.0 - alpha_s) * (cov / w_tot) + alpha_s * cov_global
        cov = 0.5 * (cov + cov.T)
        _, evecs = np.linalg.eigh(cov)
        if adaptive_rank:
            r_eff = min(r_max, max(1, int(np.floor(float(n_eff[c]) / max(float(d), 1.0)))))
        else:
            r_eff = min(r_max, max(1, int(n_act[c]) - 1))
        r_effs[c] = r_eff
        V_all[c, :r_eff, :] = evecs[:, -r_eff:].T
    return M, np.ascontiguousarray(V_all, dtype=np.float64), r_effs, r_max, n_eff


def run_realm_cpp(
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
    max_iters: int = 8,
    energy_tol: float = 1e-4,
    subspace_tol: float = 1e-3,
    cg_tol: float = 1e-6,
    warm_start: bool = True,
    seed: int = 11,
    update_edges: bool = True,
    update_basis: bool = True,
    use_macro: bool = True,
    check_connectivity: bool = False,
    n_jobs: int = 8,
    single_cg_per_round: bool = True,
    p_inner_steps: int = 5,
    adaptive_rank: bool = True,
    shrink_to_global: bool = False,
    local_bandwidth: bool = True,
    adaptive_damping: bool = False,
    edge_update_mode: str = "gibbs",
    b_mode: str = "coupled",
    reliability_c0: float = 0.0,
    xi_biharmonic: float = 0.0,
    trust_tube_B: float = 0.0,
    trust_delta0: float = 0.01,
    trust_delta1: float = 0.08,
    trust_gate_b: bool = False,
    basis_anchor_kappa: float = 0.0,
    macro_soft_alpha: float = 0.0,
    macro_conf_c0: float = 0.0,
    macro_conf_edge_b: bool = True,
    auto_spatial_mode: str = "off",
    auto_omega_max: float = 0.88,
    auto_multiscale_max_hops: int = 2,
    spec_temper_alpha: float = 0.0,
    spec_temper_clip: float = 2.5,
    copy_x: bool = True,
    return_edge_history: bool = False,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    lib = _load_realm_cpp_lib()
    lib.realm_set_num_threads(max(1, int(n_jobs)))
    has_omp = bool(lib.realm_has_openmp())
    backend_name = "cpp_openmp" if has_omp else "cpp_serial"

    n, g = X.shape
    if n < 3 or g < 2:
        raise ValueError(f"REALM requires at least 3 observations and 2 genes, got shape=({n}, {g}).")
    d_eff = min(int(d), n - 1, g)
    X_unit, x_norm2 = _prepare_unit_matrix_f32(X, lib=lib, copy_x=copy_x)

    has_spatial = coords is not None and float(omega) > 0.0
    omega_eff = float(omega) if has_spatial else 0.0
    gamma_eff = float(gamma) if use_macro else 0.0
    xi_eff = float(xi_biharmonic) if (has_spatial and float(xi_biharmonic) > 0.0) else 0.0
    n_rounds = int(max_iters) if (update_edges or update_basis or use_macro) else 1

    d_pca = min(max(30, d_eff), n - 1, g)
    u0, s0, vt0 = randomized_svd(X_unit, n_components=d_pca, n_iter=4, random_state=int(seed))
    Z_pca = (u0 * s0[None, :]).astype(np.float64, copy=False)
    Ae0 = _build_sym_knn_fast(Z_pca, k=k_expr, use_kdtree=False, lib=lib, seed=seed, local_bandwidth=local_bandwidth, n_jobs=n_jobs)
    e_indptr, e_indices, we0, e_rev = _compute_rev_indices(Ae0, lib)
    nnz_e = len(we0)

    if has_spatial:
        As0 = _build_sym_knn_fast(coords, k=k_spat, use_kdtree=True, lib=lib, seed=seed, local_bandwidth=local_bandwidth, n_jobs=n_jobs)
        s_indptr, s_indices, ws0, s_rev = _compute_rev_indices(As0, lib)
        nnz_s = len(ws0)
    else:
        As0 = None
        s_indptr = s_indices = ws0 = s_rev = None
        nnz_s = 0

    need_split_views = (float(trust_tube_B) > 0.0) or (has_spatial and auto_spatial_mode != "off" and not auto_spatial_mode.startswith("ginv_"))
    F1_view: Optional[np.ndarray] = None
    F2_view: Optional[np.ndarray] = None
    if need_split_views and x_norm2 > 1e-12:
        F1_view, F2_view = _split_gene_views(X_unit, d_v=min(20, d_pca), seed=seed)

    auto_diag: Dict[str, object] = {}
    X_data = X_unit
    data_norm2 = x_norm2
    vt_init = vt0[:d_eff]
    ms_weights = (1.0, 0.0, 0.0)
    used_multiscale = False
    if has_spatial and As0 is not None and auto_spatial_mode != "off" and x_norm2 > 1e-12:
        if auto_spatial_mode.startswith("ginv_"):
            d_pca_n = int(Z_pca.shape[1])
            Z_pca_c = np.ascontiguousarray(Z_pca, dtype=np.float64)
            d_sub = min(15, d_pca_n)
            Z_sub = np.ascontiguousarray(Z_pca_c[:, :d_sub] - np.mean(Z_pca_c[:, :d_sub], axis=0, keepdims=True), dtype=np.float64)
            d2_s15 = np.empty(nnz_s, dtype=np.float64)
            d2_e15 = np.empty(nnz_e, dtype=np.float64)
            lib.realm_edge_dist2_csr(n, d_sub, _ptr_i64(s_indptr), _ptr_i64(s_indices), _ptr_f64(Z_sub), _ptr_f64(d2_s15))
            lib.realm_edge_dist2_csr(n, d_sub, _ptr_i64(e_indptr), _ptr_i64(e_indices), _ptr_f64(Z_sub), _ptr_f64(d2_e15))
            med_s15 = float(np.median(d2_s15)) if nnz_s > 0 else 0.0
            med_e15 = float(np.median(d2_e15)) if nnz_e > 0 else 0.0
            if med_s15 <= 1e-12 or med_e15 <= 1e-12:
                auto_diag["c_cont"] = 0.0
            else:
                tail90 = float(np.quantile(d2_s15, 0.90) / (med_s15 + 1e-12))
                ds_de = float(med_s15 / (med_e15 + 1e-12))
                c_tail = float(np.clip((2.7 - tail90) / 0.6, 0.0, 1.0))
                c_inter = float(np.clip((3.2 - ds_de) / 0.8, 0.0, 1.0))
                auto_diag["tail90"] = tail90
                auto_diag["ds_de"] = ds_de
                c_cont = 0.0
                if c_tail > 0.0 and c_inter > 0.0:
                    if F1_view is None or F2_view is None:
                        F1_view, F2_view = _split_gene_views(X_unit, d_v=min(20, d_pca), seed=seed)
                    auto_diag.update(_auto_spatial_diagnostics(Ae0, As0, F1_view, F2_view, seed=seed))
                    Zd_pca = np.empty_like(Z_pca_c)
                    lib.realm_degree_normalize_z(n, d_pca_n, _ptr_i64(s_indptr), _ptr_f64(ws0), _ptr_f64(Z_pca_c), _ptr_f64(Zd_pca), ctypes.POINTER(ctypes.c_double)())
                    d2_sp = np.empty(nnz_s, dtype=np.float64)
                    lib.realm_edge_dist2_csr(n, d_pca_n, _ptr_i64(s_indptr), _ptr_i64(s_indices), _ptr_f64(Zd_pca), _ptr_f64(d2_sp))
                    eta_sp = max(float(tilde_eta_s) * float(np.median(0.5 * float(lam) * d2_sp)), 1e-6)
                    g_ns = np.empty(n, dtype=np.float64)
                    lib.realm_crossview_edge_gate_csr(
                        n, d_pca_n, int(F1_view.shape[1]), _ptr_i64(s_indptr), _ptr_i64(s_indices), _ptr_f64(ws0),
                        _ptr_f64(Zd_pca), _ptr_f64(F1_view), _ptr_f64(F2_view),
                        float(lam), eta_sp, 0.01, 0.08, 1.0,
                        _ptr_f64(g_ns), ctypes.POINTER(ctypes.c_double)(), ctypes.POINTER(ctypes.c_double)(), ctypes.POINTER(ctypes.c_double)(),
                    )
                    g_s_pca_mean = float(np.mean(g_ns))
                    r2_e = max(1.0 - float(auto_diag["e_e"]), 0.05)
                    gs_norm = g_s_pca_mean / r2_e
                    c_cont = float(np.clip((0.18 - gs_norm) / 0.08, 0.0, 1.0)) * c_tail * c_inter
                    auto_diag["g_s_pca_mean"] = g_s_pca_mean
                    auto_diag["gs_norm"] = gs_norm
                    auto_diag["c_cont"] = c_cont
                    hop2_gain = float(auto_diag["hop2_gain"])
                    hop3_gain = float(auto_diag["hop3_gain"])
                    if auto_spatial_mode in ("ginv_omega", "ginv_omega_ms", "ginv_omega_ms3") and c_cont > 0.0:
                        hi_om = max(float(omega), float(auto_omega_max))
                        omega_eff = float(min(hi_om, float(omega) + (hi_om - float(omega)) * c_cont))
                    if auto_spatial_mode in ("ginv_ms", "ginv_omega_ms", "ginv_omega_ms3") and c_cont > 0.0 and hop2_gain > 0.015:
                        _, B_s_full = _build_boundary_aware_rw(As0, Z_pca_c)
                        f0 = Z_pca_c
                        f1 = B_s_full @ f0
                        f2 = B_s_full @ f1
                        s_ms = c_cont * float(np.clip((hop2_gain - 0.015) / 0.08, 0.0, 1.0))
                        use_3h = (auto_spatial_mode == "ginv_omega_ms3") or (int(auto_multiscale_max_hops) >= 3)
                        if use_3h and hop3_gain > 0.01:
                            f3 = B_s_full @ f2
                            a1 = 0.30 * s_ms
                            a2 = 0.25 * s_ms
                            a3 = 0.15 * c_cont * float(np.clip((hop3_gain - 0.01) / 0.06, 0.0, 1.0))
                            a0 = max(0.30, 1.0 - a1 - a2 - a3)
                            ms_weights = (a0, a1, a2)
                            Y_raw = np.hstack([np.sqrt(a0) * f0, np.sqrt(a1) * f1, np.sqrt(a2) * f2, np.sqrt(a3) * f3]).astype(np.float32, copy=False)
                        else:
                            a1 = 0.35 * s_ms
                            a2 = 0.25 * s_ms
                            a0 = max(0.40, 1.0 - a1 - a2)
                            ms_weights = (a0, a1, a2)
                            Y_raw = np.hstack([np.sqrt(a0) * f0, np.sqrt(a1) * f1, np.sqrt(a2) * f2]).astype(np.float32, copy=False)
                        X_data, data_norm2 = _prepare_unit_matrix_f32(Y_raw, lib=lib, copy_x=False)
                        d_eff = min(int(d), n - 1, X_data.shape[1])
                        _, _, vt_y = randomized_svd(X_data, n_components=d_eff, n_iter=3, random_state=int(seed))
                        vt_init = vt_y[:d_eff]
                        used_multiscale = True
                else:
                    auto_diag["c_cont"] = 0.0
        elif F1_view is not None and F2_view is not None:
            auto_diag = _auto_spatial_diagnostics(Ae0, As0, F1_view, F2_view, seed=seed)
            spat_adv = float(auto_diag["spat_adv"])
            hop2_gain = float(auto_diag["hop2_gain"])
            hop3_gain = float(auto_diag["hop3_gain"])
            if auto_spatial_mode.startswith("cont_"):
                d_pca_n = int(Z_pca.shape[1])
                Z_pca_c = np.ascontiguousarray(Z_pca, dtype=np.float64)
                Zd_pca = np.empty_like(Z_pca_c)
                lib.realm_degree_normalize_z(n, d_pca_n, _ptr_i64(s_indptr), _ptr_f64(ws0), _ptr_f64(Z_pca_c), _ptr_f64(Zd_pca), ctypes.POINTER(ctypes.c_double)())
                d2_sp = np.empty(nnz_s, dtype=np.float64)
                lib.realm_edge_dist2_csr(n, d_pca_n, _ptr_i64(s_indptr), _ptr_i64(s_indices), _ptr_f64(Zd_pca), _ptr_f64(d2_sp))
                eta_sp = max(float(tilde_eta_s) * float(np.median(0.5 * float(lam) * d2_sp)), 1e-6)
                g_ns = np.empty(n, dtype=np.float64)
                lib.realm_crossview_edge_gate_csr(
                    n, d_pca_n, int(F1_view.shape[1]), _ptr_i64(s_indptr), _ptr_i64(s_indices), _ptr_f64(ws0),
                    _ptr_f64(Zd_pca), _ptr_f64(F1_view), _ptr_f64(F2_view),
                    float(lam), eta_sp, 0.01, 0.08, 1.0,
                    _ptr_f64(g_ns), ctypes.POINTER(ctypes.c_double)(), ctypes.POINTER(ctypes.c_double)(), ctypes.POINTER(ctypes.c_double)(),
                )
                g_s_pca_mean = float(np.mean(g_ns))
                c_cont = float(np.clip((0.22 - g_s_pca_mean) / 0.14, 0.0, 1.0))
                auto_diag["g_s_pca_mean"] = g_s_pca_mean
                auto_diag["c_cont"] = c_cont
                if auto_spatial_mode in ("cont_omega", "cont_omega_ms", "cont_omega_ms3") and c_cont > 0.0:
                    omega_eff = float(min(float(auto_omega_max), float(omega) + (float(auto_omega_max) - float(omega)) * c_cont))
                if auto_spatial_mode in ("cont_ms", "cont_omega_ms", "cont_omega_ms3") and c_cont > 0.0 and hop2_gain > 0.015:
                    _, B_s_full = _build_boundary_aware_rw(As0, Z_pca_c)
                    f0 = Z_pca_c
                    f1 = B_s_full @ f0
                    f2 = B_s_full @ f1
                    s_ms = c_cont * float(np.clip((hop2_gain - 0.015) / 0.08, 0.0, 1.0))
                    use_3h = (auto_spatial_mode == "cont_omega_ms3") or (int(auto_multiscale_max_hops) >= 3)
                    if use_3h and hop3_gain > 0.01:
                        f3 = B_s_full @ f2
                        a1 = 0.30 * s_ms
                        a2 = 0.25 * s_ms
                        a3 = 0.15 * c_cont * float(np.clip((hop3_gain - 0.01) / 0.06, 0.0, 1.0))
                        a0 = max(0.30, 1.0 - a1 - a2 - a3)
                        ms_weights = (a0, a1, a2)
                        Y_raw = np.hstack([np.sqrt(a0) * f0, np.sqrt(a1) * f1, np.sqrt(a2) * f2, np.sqrt(a3) * f3]).astype(np.float32, copy=False)
                    else:
                        a1 = 0.35 * s_ms
                        a2 = 0.25 * s_ms
                        a0 = max(0.40, 1.0 - a1 - a2)
                        ms_weights = (a0, a1, a2)
                        Y_raw = np.hstack([np.sqrt(a0) * f0, np.sqrt(a1) * f1, np.sqrt(a2) * f2]).astype(np.float32, copy=False)
                    X_data, data_norm2 = _prepare_unit_matrix_f32(Y_raw, lib=lib, copy_x=False)
                    d_eff = min(int(d), n - 1, X_data.shape[1])
                    _, _, vt_y = randomized_svd(X_data, n_components=d_eff, n_iter=3, random_state=int(seed))
                    vt_init = vt_y[:d_eff]
                    used_multiscale = True
            else:
                if auto_spatial_mode in ("omega", "omega_ms") and spat_adv > 0.0:
                    frac = float(np.clip(spat_adv / 0.12, 0.0, 1.0))
                    hi_om = max(float(omega), float(auto_omega_max))
                    omega_eff = float(min(hi_om, float(omega) + (hi_om - float(omega)) * frac))
                if auto_spatial_mode in ("ms", "omega_ms") and hop2_gain > 0.015:
                    _, B_s_full = _build_boundary_aware_rw(As0, Z_pca)
                    f0 = Z_pca
                    f1 = B_s_full @ f0
                    f2 = B_s_full @ f1
                    s_ms = float(np.clip((hop2_gain - 0.015) / 0.08, 0.0, 1.0))
                    if int(auto_multiscale_max_hops) >= 3 and hop3_gain > 0.01:
                        f3 = B_s_full @ f2
                        a1 = 0.30 * s_ms
                        a2 = 0.25 * s_ms
                        a3 = 0.15 * float(np.clip((hop3_gain - 0.01) / 0.06, 0.0, 1.0))
                        a0 = max(0.30, 1.0 - a1 - a2 - a3)
                        ms_weights = (a0, a1, a2)
                        Y_raw = np.hstack([np.sqrt(a0) * f0, np.sqrt(a1) * f1, np.sqrt(a2) * f2, np.sqrt(a3) * f3]).astype(np.float32, copy=False)
                    else:
                        a1 = 0.35 * s_ms
                        a2 = 0.25 * s_ms
                        a0 = max(0.40, 1.0 - a1 - a2)
                        ms_weights = (a0, a1, a2)
                        Y_raw = np.hstack([np.sqrt(a0) * f0, np.sqrt(a1) * f1, np.sqrt(a2) * f2]).astype(np.float32, copy=False)
                    X_data, data_norm2 = _prepare_unit_matrix_f32(Y_raw, lib=lib, copy_x=False)
                    d_eff = min(int(d), n - 1, X_data.shape[1])
                    _, _, vt_y = randomized_svd(X_data, n_components=d_eff, n_iter=3, random_state=int(seed))
                    vt_init = vt_y[:d_eff]
                    used_multiscale = True

    del Z_pca, u0, s0, vt0

    u_indptr, u_indices, u_to_e, u_to_s = _build_union_mapping(n, e_indptr, e_indices, s_indptr, s_indices, lib)
    nnz_u = len(u_indices)

    we_cur = we0.copy()
    ws_cur = ws0.copy() if ws0 is not None else None
    we_cand = np.empty_like(we0)
    ws_cand = np.empty_like(ws0) if ws0 is not None else None
    we_try = np.empty_like(we0)
    ws_try = np.empty_like(ws0) if ws0 is not None else None
    wu_cur = np.empty(nnz_u, dtype=np.float64)
    wu_try = np.empty(nnz_u, dtype=np.float64)

    lib.realm_fuse_union_gather(nnz_u, _ptr_i64(u_to_e), _ptr_f64(we_cur), _ptr_i64(u_to_s), _ptr_f64(ws_cur), omega_eff, _ptr_f64(wu_cur))

    pcg_r = np.empty((n, d_eff), dtype=np.float64)
    pcg_p = np.empty((n, d_eff), dtype=np.float64)
    pcg_q = np.empty((n, d_eff), dtype=np.float64)
    pcg_wnorm = np.empty(nnz_u, dtype=np.float64)
    cg_all_converged = True

    def _solve_cg(
        wu: np.ndarray,
        rhs: np.ndarray,
        gamma_c: float,
        x_init: Optional[np.ndarray],
        rho_vec: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float, int]:
        nonlocal cg_all_converged
        Z_out = np.ascontiguousarray(x_init.copy(), dtype=np.float64) if x_init is not None else np.zeros((n, d_eff), dtype=np.float64)
        rhs_c = np.ascontiguousarray(rhs, dtype=np.float64)
        mres = ctypes.c_double(0.0)
        tits = ctypes.c_int32(0)
        rc = lib.realm_block_pcg_csr_ext2(
            n, d_eff, _ptr_i64(u_indptr), _ptr_i64(u_indices), _ptr_f64(wu),
            float(gamma_c), _ptr_f64(rho_vec), float(lam), _ptr_f64(rhs_c), _ptr_f64(Z_out),
            float(cg_tol), 300, ctypes.byref(mres), ctypes.byref(tits),
            xi_eff, _ptr_i64(s_indptr), _ptr_i64(s_indices), _ptr_f64(ws0),
            _ptr_f64(pcg_r), _ptr_f64(pcg_p), _ptr_f64(pcg_q), _ptr_f64(pcg_wnorm),
        )
        if rc < 0:
            raise RuntimeError(f"realm_block_pcg_csr_ext2 failed with rc={rc}")
        if rc == 1:
            cg_all_converged = False
            warnings.warn(f"REALM PCG reached maxiter=300 with max_rel_res={mres.value:.2e}", RuntimeWarning)
        return Z_out, float(mres.value), int(tits.value)

    W_g = np.ascontiguousarray(vt_init.T, dtype=np.float64)
    XWg0 = _mm_xw(X_data, W_g)
    Z_cur, res0, cg_it0 = _solve_cg(wu_cur, XWg0, 0.0, None)
    del XWg0
    XtZ0 = _mm_xtz(X_data, Z_cur)
    u_w0, s_w0, vt_w0 = np.linalg.svd(XtZ0, full_matrices=False)
    W_g = np.ascontiguousarray(u_w0 @ vt_w0, dtype=np.float64)
    W_ref = W_g.copy() if float(basis_anchor_kappa) > 0.0 else None
    kappa_eff = float(basis_anchor_kappa) * float(s_w0[0]) if (float(basis_anchor_kappa) > 0.0 and len(s_w0) > 0) else 0.0
    XWg_cur = _mm_xw(X_data, W_g)
    if single_cg_per_round:
        res1, cg_it1 = res0, 0
    else:
        Z_cur, res1, cg_it1 = _solve_cg(wu_cur, XWg_cur, 0.0, Z_cur if warm_start else None)
    total_cg_iters = int(cg_it0 + cg_it1)

    Zd_buf = np.empty((n, d_eff), dtype=np.float64)
    lib.realm_degree_normalize_z(n, d_eff, _ptr_i64(u_indptr), _ptr_f64(wu_cur), _ptr_f64(Z_cur), _ptr_f64(Zd_buf), ctypes.POINTER(ctypes.c_double)())
    d2_e0 = np.empty(nnz_e, dtype=np.float64)
    lib.realm_edge_dist2_csr(n, d_eff, _ptr_i64(e_indptr), _ptr_i64(e_indices), _ptr_f64(Zd_buf), _ptr_f64(d2_e0))
    med_e0 = float(np.median(0.5 * float(lam) * d2_e0))
    del d2_e0
    damp_mult_e = 1.0
    damp_mult_s = 1.0
    if adaptive_damping:
        if n < 1000:
            damp_mult_e *= float(np.sqrt(1000.0 / max(float(n), 50.0)))
            damp_mult_s *= float(np.sqrt(1000.0 / max(float(n), 50.0)))
    eta_e = max(float(tilde_eta_e) * damp_mult_e * med_e0, 1e-6)
    if has_spatial and s_indptr is not None and s_indices is not None:
        d2_s0 = np.empty(nnz_s, dtype=np.float64)
        lib.realm_edge_dist2_csr(n, d_eff, _ptr_i64(s_indptr), _ptr_i64(s_indices), _ptr_f64(Zd_buf), _ptr_f64(d2_s0))
        med_s0 = float(np.median(0.5 * float(lam) * d2_s0))
        if adaptive_damping:
            q90_s0 = float(np.quantile(0.5 * float(lam) * d2_s0, 0.90))
            tail_ratio = q90_s0 / max(med_s0, 1e-12)
            if tail_ratio < 4.5:
                damp_mult_s *= float(np.clip(4.5 / max(tail_ratio, 1.5), 1.0, 2.5))
        del d2_s0
        eta_s = max(float(tilde_eta_s) * damp_mult_s * med_s0, 1e-6)
    else:
        med_s0 = 1.0
        eta_s = 1.0

    we_min: Optional[np.ndarray] = None
    we_max: Optional[np.ndarray] = None
    ws_min: Optional[np.ndarray] = None
    ws_max: Optional[np.ndarray] = None
    edge_b_scale_e: Optional[np.ndarray] = None
    edge_b_scale_s: Optional[np.ndarray] = None
    g_e_mean = 1.0
    g_s_mean = 1.0
    if float(trust_tube_B) > 0.0 and F1_view is not None and F2_view is not None:
        d_v = int(F1_view.shape[1])
        g_node_e = np.empty(n, dtype=np.float64)
        g_edge_e = np.empty(nnz_e, dtype=np.float64)
        we_min = np.empty(nnz_e, dtype=np.float64)
        we_max = np.empty(nnz_e, dtype=np.float64)
        lib.realm_crossview_edge_gate_csr(
            n, d_eff, d_v, _ptr_i64(e_indptr), _ptr_i64(e_indices), _ptr_f64(we0),
            _ptr_f64(Zd_buf), _ptr_f64(F1_view), _ptr_f64(F2_view),
            float(lam), eta_e, float(trust_delta0), float(trust_delta1), float(trust_tube_B),
            _ptr_f64(g_node_e), _ptr_f64(g_edge_e), _ptr_f64(we_min), _ptr_f64(we_max),
        )
        g_e_mean = float(np.mean(g_node_e))
        if trust_gate_b:
            edge_b_scale_e = g_edge_e
        if has_spatial and s_indptr is not None and s_indices is not None and ws0 is not None:
            g_node_s = np.empty(n, dtype=np.float64)
            g_edge_s = np.empty(nnz_s, dtype=np.float64)
            ws_min = np.empty(nnz_s, dtype=np.float64)
            ws_max = np.empty(nnz_s, dtype=np.float64)
            lib.realm_crossview_edge_gate_csr(
                n, d_eff, d_v, _ptr_i64(s_indptr), _ptr_i64(s_indices), _ptr_f64(ws0),
                _ptr_f64(Zd_buf), _ptr_f64(F1_view), _ptr_f64(F2_view),
                float(lam), eta_s, float(trust_delta0), float(trust_delta1), float(trust_tube_B),
                _ptr_f64(g_node_s), _ptr_f64(g_edge_s), _ptr_f64(ws_min), _ptr_f64(ws_max),
            )
            g_s_mean = float(np.mean(g_node_s))
            if trust_gate_b:
                edge_b_scale_s = g_edge_s
    del F1_view, F2_view

    P_cur: Optional[np.ndarray] = None
    R_cur: Optional[np.ndarray] = None
    M_cur: Optional[np.ndarray] = None
    V_cur: Optional[np.ndarray] = None
    r_effs_cur: Optional[np.ndarray] = None
    r_max_cur = 1
    tau_p = 0.05
    k_mac = 0
    rho_mac = 1.0
    rho_node: Optional[np.ndarray] = None
    b_e = 0.0
    b_s = 0.0
    d2_buf: Optional[np.ndarray] = None
    P_cand: Optional[np.ndarray] = None
    P_try: Optional[np.ndarray] = None
    R_buf: Optional[np.ndarray] = None

    if use_macro:
        P0 = _unsupervised_macro_init_fast(Z_cur, resolution=macro_resolution, seed=seed, lib=lib)
        k_mac = int(P0.shape[1])
        if float(macro_soft_alpha) > 0.0:
            deg_e = np.asarray(Ae0.sum(axis=1)).ravel()
            inv_de = np.where(deg_e > 1e-12, 1.0 / deg_e, 0.0)
            P_diff = (sparse.diags(inv_de) @ Ae0) @ P0
            P0 = (1.0 - float(macro_soft_alpha)) * P0 + float(macro_soft_alpha) * P_diff
            P0 = np.maximum(P0, 1e-4 / max(1, k_mac))
            P0 /= np.sum(P0, axis=1, keepdims=True)
            P0 = np.ascontiguousarray(P0, dtype=np.float64)

        if float(macro_conf_c0) > 0.0:
            A_u0 = sparse.csr_matrix((wu_cur, u_indices, u_indptr), shape=(n, n))
            deg_u = np.asarray(A_u0.sum(axis=1)).ravel()
            inv_du = np.where(deg_u > 1e-12, 1.0 / deg_u, 0.0)
            P_bar = (sparse.diags(inv_du) @ A_u0) @ P0
            c_idx = np.argmax(P0, axis=1)
            row_ar = np.arange(n, dtype=np.int64)
            p_self = P_bar[row_ar, c_idx]
            P_bar_other = P_bar.copy()
            P_bar_other[row_ar, c_idx] = -1.0
            p_second = np.max(P_bar_other, axis=1)
            margin = np.clip(p_self - p_second, 0.0, 1.0)
            n_core = np.bincount(c_idx, weights=p_self, minlength=k_mac)
            size_factor = n_core[c_idx] / (n_core[c_idx] + float(macro_conf_c0))
            rho_node = np.ascontiguousarray(margin * size_factor, dtype=np.float64)
            rho_mac = float(np.mean(rho_node))
            if macro_conf_edge_b:
                rows_e = np.repeat(np.arange(n, dtype=np.int64), np.diff(e_indptr))
                sc_e = np.sqrt(rho_node[rows_e] * rho_node[e_indices])
                edge_b_scale_e = sc_e if edge_b_scale_e is None else (edge_b_scale_e * sc_e)
                if has_spatial and s_indptr is not None and s_indices is not None:
                    rows_s = np.repeat(np.arange(n, dtype=np.int64), np.diff(s_indptr))
                    sc_s = np.sqrt(rho_node[rows_s] * rho_node[s_indices])
                    edge_b_scale_s = sc_s if edge_b_scale_s is None else (edge_b_scale_s * sc_s)

        M_cur, V_cur, r_effs_cur, r_max_cur, n_eff0 = _fit_macro_subspaces_cpp(
            Z_cur, P0, lib=lib, subspace_rank=subspace_rank,
            adaptive_rank=adaptive_rank, shrink_to_global=shrink_to_global,
            rho_node=rho_node,
        )
        rho_scalar = 1.0
        if float(reliability_c0) > 0.0:
            ne_med = float(np.median(n_eff0)) if len(n_eff0) > 0 else 0.0
            rho_scalar = ne_med / (ne_med + float(reliability_c0))
            rho_mac = rho_scalar
        base_e = med_e0 if b_mode == "med" else eta_e
        base_s = med_s0 if b_mode == "med" else eta_s
        b_e = float(beta) * rho_scalar * base_e if update_edges else 0.0
        b_s = float(beta) * rho_scalar * base_s if (update_edges and has_spatial) else 0.0

        d2_buf = np.empty((n, k_mac), dtype=np.float64)
        d2_gap = np.empty(n, dtype=np.float64)
        lib.realm_macro_eval_d2(
            n, d_eff, k_mac, r_max_cur,
            _ptr_f64(Z_cur), _ptr_f64(M_cur), _ptr_f64(V_cur), _ptr_i32(r_effs_cur),
            _ptr_f64(d2_buf), _ptr_f64(d2_gap),
        )
        tau_p = max(float(tilde_tau) * gamma_eff * float(np.median(d2_gap) + 1e-6), 1e-6)
        del d2_gap
        P_cur = np.empty((n, k_mac), dtype=np.float64)
        P_cand = np.empty((n, k_mac), dtype=np.float64)
        P_try = np.empty((n, k_mac), dtype=np.float64)
        lib.realm_macro_p_update_coupled_ext(
            n, k_mac, _ptr_f64(d2_buf), _ptr_f64(P0), _ptr_f64(rho_node),
            _ptr_i64(e_indptr), _ptr_i64(e_indices), _ptr_f64(we_cur), _ptr_f64(edge_b_scale_e),
            _ptr_i64(s_indptr), _ptr_i64(s_indices), _ptr_f64(ws_cur), _ptr_f64(edge_b_scale_s),
            omega_eff, gamma_eff, tau_p, b_e, b_s, int(p_inner_steps), _ptr_f64(P_cur),
        )
        del P0
        R_cur = np.empty((n, d_eff), dtype=np.float64)
        R_buf = np.empty((n, d_eff), dtype=np.float64)
        res_sum_cur = float(lib.realm_macro_target_and_energy_ext(
            n, d_eff, k_mac, r_max_cur,
            _ptr_f64(Z_cur), _ptr_f64(M_cur), _ptr_f64(V_cur), _ptr_i32(r_effs_cur),
            _ptr_f64(P_cur), _ptr_f64(rho_node), _ptr_f64(R_cur),
        ))
    else:
        res_sum_cur = 0.0

    def _edge_energy(Z: np.ndarray, wu: np.ndarray, we: np.ndarray, ws: Optional[np.ndarray], P: Optional[np.ndarray]) -> float:
        return float(lib.realm_edge_energy_csr_ext(
            n, d_eff, k_mac,
            _ptr_i64(u_indptr), _ptr_i64(u_indices), _ptr_f64(wu),
            _ptr_i64(e_indptr), _ptr_i64(e_indices), _ptr_f64(we), _ptr_f64(we0),
            _ptr_i64(s_indptr), _ptr_i64(s_indices), _ptr_f64(ws), _ptr_f64(ws0),
            _ptr_f64(Z), _ptr_f64(P),
            omega_eff, float(lam), eta_e, eta_s, b_e, b_s,
            _ptr_f64(edge_b_scale_e), _ptr_f64(edge_b_scale_s),
        ))

    def _exact_macro_residual(
        Z: np.ndarray,
        P: Optional[np.ndarray],
        M_s: Optional[np.ndarray],
        V_s: Optional[np.ndarray],
        re_s: Optional[np.ndarray],
        rm_s: int,
        precomputed_res_sum: Optional[float] = None,
    ) -> float:
        if gamma_eff <= 0.0 or P is None or M_s is None or V_s is None or re_s is None:
            return 0.0
        if precomputed_res_sum is None:
            res_sum = float(lib.realm_macro_target_and_energy_ext(
                n, d_eff, k_mac, rm_s,
                _ptr_f64(Z), _ptr_f64(M_s), _ptr_f64(V_s), _ptr_i32(re_s),
                _ptr_f64(P), _ptr_f64(rho_node), ctypes.POINTER(ctypes.c_double)(),
            ))
        else:
            res_sum = precomputed_res_sum
        ent = float(lib.realm_p_entropy(n, k_mac, _ptr_f64(P)))
        return float(gamma_eff * res_sum + tau_p * ent)

    def _p_obj_from_d2(P: np.ndarray, we: np.ndarray, ws: Optional[np.ndarray]) -> float:
        assert d2_buf is not None
        return float(lib.realm_macro_p_obj_from_d2_ext(
            n, k_mac, _ptr_f64(d2_buf), _ptr_f64(P), _ptr_f64(rho_node),
            _ptr_i64(e_indptr), _ptr_i64(e_indices), _ptr_f64(we), _ptr_f64(edge_b_scale_e),
            _ptr_i64(s_indptr), _ptr_i64(s_indices), _ptr_f64(ws), _ptr_f64(edge_b_scale_s),
            omega_eff, gamma_eff, tau_p, b_e, b_s,
        ))

    def _biharm_energy(Z: np.ndarray) -> float:
        if xi_eff <= 0.0 or s_indptr is None or s_indices is None or ws0 is None:
            return 0.0
        return xi_eff * float(lib.realm_biharmonic_energy_csr(
            n, d_eff, _ptr_i64(s_indptr), _ptr_i64(s_indices), _ptr_f64(ws0), _ptr_f64(Z),
        ))

    def _basis_anchor_energy(W_mat: np.ndarray) -> float:
        if kappa_eff <= 0.0 or W_ref is None:
            return 0.0
        return float(kappa_eff * (2.0 * float(d_eff) - 2.0 * float(np.einsum("ij,ij->", W_mat, W_ref))))

    def _full_energy_with_edge(
        Z: np.ndarray,
        W_mat: np.ndarray,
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
        recon = float(data_norm2 - 2.0 * np.einsum("ij,ij->", Z, XWg) + np.einsum("ij,ij->", Z, Z))
        e_edge = _edge_energy(Z, wu, we, ws, P)
        e_mac = _exact_macro_residual(Z, P, M_s, V_s, re_s, rm_s, precomputed_res_sum=precomputed_res_sum)
        e_bh = _biharm_energy(Z)
        e_ba = _basis_anchor_energy(W_mat)
        return recon + e_edge + e_mac + e_bh + e_ba, e_edge

    energy_prev, e_edge_cur = _full_energy_with_edge(
        Z_cur, W_g, XWg_cur, wu_cur, we_cur, ws_cur, P_cur, M_cur, V_cur, r_effs_cur, r_max_cur,
        precomputed_res_sum=res_sum_cur if use_macro else None,
    )
    Q_prev, _ = np.linalg.qr(Z_cur - np.mean(Z_cur, axis=0, keepdims=True), mode="reduced")
    n_comp0 = _count_positive_components(n, u_indptr, u_indices, wu_cur, lib=lib)

    traj: List[Dict[str, float]] = [{
        "iter": 0,
        "energy": float(energy_prev),
        "rel_energy_drop": 0.0,
        "subspace_delta": 0.0,
        "n_components": n_comp0,
        "max_cg_rel_residual": float(max(res0, res1)),
        "cg_iters": int(cg_it0 + cg_it1),
    }]

    Ae_hist = [sparse.csr_matrix((we_cur.copy(), e_indices.copy(), e_indptr.copy()), shape=(n, n))] if return_edge_history else []
    As_hist = (
        [sparse.csr_matrix((ws_cur.copy(), s_indices.copy(), s_indptr.copy()), shape=(n, n))]
        if (return_edge_history and has_spatial and ws_cur is not None and s_indices is not None and s_indptr is not None)
        else []
    )

    edge_attempts = 0
    edge_accepts = 0
    p_attempts = 0
    p_accepts = 0
    global_rejects = 0
    use_exact_edge = (edge_update_mode == "exact_grad")

    for it in range(1, n_rounds):
        iter_cg_iters = 0
        we_next = we_cur
        ws_next = ws_cur
        wu_next = wu_cur
        edge_accepted_flag = False
        if update_edges:
            edge_attempts += 1
            if use_exact_edge:
                lib.realm_exact_edge_target_csr(
                    n, d_eff, k_mac,
                    _ptr_i64(u_indptr), _ptr_i64(u_indices), _ptr_f64(wu_cur),
                    _ptr_i64(e_indptr), _ptr_i64(e_indices), _ptr_f64(we0),
                    _ptr_f64(Z_cur), _ptr_f64(P_cur), float(lam), b_e, eta_e, _ptr_f64(we_cand),
                )
                if has_spatial and ws_cand is not None and s_indptr is not None:
                    lib.realm_exact_edge_target_csr(
                        n, d_eff, k_mac,
                        _ptr_i64(u_indptr), _ptr_i64(u_indices), _ptr_f64(wu_cur),
                        _ptr_i64(s_indptr), _ptr_i64(s_indices), _ptr_f64(ws0),
                        _ptr_f64(Z_cur), _ptr_f64(P_cur), float(lam), b_s, eta_s, _ptr_f64(ws_cand),
                    )
            else:
                lib.realm_degree_normalize_z(n, d_eff, _ptr_i64(u_indptr), _ptr_f64(wu_cur), _ptr_f64(Z_cur), _ptr_f64(Zd_buf), ctypes.POINTER(ctypes.c_double)())
                lib.realm_gibbs_update_csr_ext(
                    n, d_eff, k_mac, _ptr_i64(e_indptr), _ptr_i64(e_indices), _ptr_i64(e_rev),
                    _ptr_f64(we0), _ptr_f64(Zd_buf), _ptr_f64(P_cur), float(lam), b_e, eta_e,
                    _ptr_f64(edge_b_scale_e), _ptr_f64(we_min), _ptr_f64(we_max), _ptr_f64(we_cand),
                )
                if has_spatial and ws_cand is not None and s_indptr is not None:
                    lib.realm_gibbs_update_csr_ext(
                        n, d_eff, k_mac, _ptr_i64(s_indptr), _ptr_i64(s_indices), _ptr_i64(s_rev),
                        _ptr_f64(ws0), _ptr_f64(Zd_buf), _ptr_f64(P_cur), float(lam), b_s, eta_s,
                        _ptr_f64(edge_b_scale_s), _ptr_f64(ws_min), _ptr_f64(ws_max), _ptr_f64(ws_cand),
                    )
            e0_edge = e_edge_cur
            alpha = 1.0
            n_bt = 8 if use_exact_edge else 6
            blend_fn = lib.realm_blend_weights_log_csr if use_exact_edge else lib.realm_blend_weights_csr
            for _ in range(n_bt):
                blend_fn(nnz_e, _ptr_f64(we_cur), _ptr_f64(we_cand), alpha, _ptr_f64(we_try))
                if has_spatial and ws_cur is not None and ws_cand is not None and ws_try is not None:
                    blend_fn(nnz_s, _ptr_f64(ws_cur), _ptr_f64(ws_cand), alpha, _ptr_f64(ws_try))
                lib.realm_fuse_union_gather(nnz_u, _ptr_i64(u_to_e), _ptr_f64(we_try), _ptr_i64(u_to_s), _ptr_f64(ws_try), omega_eff, _ptr_f64(wu_try))
                e_try_edge = _edge_energy(Z_cur, wu_try, we_try, ws_try, P_cur)
                if np.isfinite(e_try_edge) and e_try_edge <= e0_edge + 1e-9:
                    we_next = we_try
                    ws_next = ws_try if ws_try is not None else None
                    wu_next = wu_try
                    edge_accepted_flag = True
                    edge_accepts += 1
                    break
                alpha *= 0.5

        rhs = XWg_cur + (gamma_eff * R_cur if (use_macro and R_cur is not None) else 0.0)
        Z_next, res_a, it_a = _solve_cg(wu_next, rhs, gamma_eff, Z_cur if warm_start else None, rho_vec=rho_node)
        iter_cg_iters += it_a

        W_next = W_g
        XWg_next = XWg_cur
        res_b = res_a
        if update_basis:
            M_basis = _mm_xtz(X_data, Z_next)
            if kappa_eff > 0.0 and W_ref is not None:
                M_basis = M_basis + kappa_eff * W_ref
            W_next = _polar_orthonormal(M_basis)
            XWg_next = _mm_xw(X_data, W_next)
            if not single_cg_per_round:
                rhs2 = XWg_next + (gamma_eff * R_cur if (use_macro and R_cur is not None) else 0.0)
                Z_next, res_b, it_b = _solve_cg(wu_next, rhs2, gamma_eff, Z_next if warm_start else None, rho_vec=rho_node)
                iter_cg_iters += it_b
        total_cg_iters += iter_cg_iters

        P_next = P_cur
        R_next = R_cur
        M_next = M_cur
        V_next = V_cur
        r_effs_next = r_effs_cur
        r_max_next = r_max_cur
        res_sum_next: Optional[float] = None
        p_src_tag = 0
        r_swapped_flag = False
        if use_macro and P_cur is not None and d2_buf is not None and P_cand is not None and P_try is not None and R_buf is not None:
            e_sub_old = float(lib.realm_macro_target_and_energy_ext(
                n, d_eff, k_mac, r_max_cur,
                _ptr_f64(Z_next), _ptr_f64(M_cur), _ptr_f64(V_cur), _ptr_i32(r_effs_cur),
                _ptr_f64(P_cur), _ptr_f64(rho_node), ctypes.POINTER(ctypes.c_double)(),
            ))
            M_cand, V_cand, re_cand, rm_cand, _ = _fit_macro_subspaces_cpp(
                Z_next, P_cur, lib=lib, subspace_rank=subspace_rank,
                adaptive_rank=adaptive_rank, shrink_to_global=shrink_to_global,
                rho_node=rho_node,
            )
            e_sub_check = float(lib.realm_macro_target_and_energy_ext(
                n, d_eff, k_mac, rm_cand,
                _ptr_f64(Z_next), _ptr_f64(M_cand), _ptr_f64(V_cand), _ptr_i32(re_cand),
                _ptr_f64(P_cur), _ptr_f64(rho_node), ctypes.POINTER(ctypes.c_double)(),
            ))
            if np.isfinite(e_sub_check) and e_sub_check <= e_sub_old + 1e-9:
                M_next, V_next, r_effs_next, r_max_next = M_cand, V_cand, re_cand, rm_cand

            lib.realm_macro_eval_d2(
                n, d_eff, k_mac, r_max_next,
                _ptr_f64(Z_next), _ptr_f64(M_next), _ptr_f64(V_next), _ptr_i32(r_effs_next),
                _ptr_f64(d2_buf), ctypes.POINTER(ctypes.c_double)(),
            )
            e_mac_before = _p_obj_from_d2(P_cur, we_next, ws_next)
            p_attempts += 1
            lib.realm_macro_p_update_coupled_ext(
                n, k_mac, _ptr_f64(d2_buf), _ptr_f64(P_cur), _ptr_f64(rho_node),
                _ptr_i64(e_indptr), _ptr_i64(e_indices), _ptr_f64(we_next), _ptr_f64(edge_b_scale_e),
                _ptr_i64(s_indptr), _ptr_i64(s_indices), _ptr_f64(ws_next), _ptr_f64(edge_b_scale_s),
                omega_eff, gamma_eff, tau_p, b_e, b_s, int(p_inner_steps), _ptr_f64(P_cand),
            )
            e_mac_after = _p_obj_from_d2(P_cand, we_next, ws_next)
            if np.isfinite(e_mac_after) and e_mac_after <= e_mac_before + 1e-9:
                P_next = P_cand
                p_src_tag = 1
                p_accepts += 1
            else:
                alpha_p = 0.5
                for _ in range(5):
                    np.multiply(P_cur, 1.0 - alpha_p, out=P_try)
                    P_try += alpha_p * P_cand
                    e_try = _p_obj_from_d2(P_try, we_next, ws_next)
                    if np.isfinite(e_try) and e_try <= e_mac_before + 1e-9:
                        P_next = P_try
                        p_src_tag = 2
                        p_accepts += 1
                        break
                    alpha_p *= 0.5

            res_sum_next = float(lib.realm_macro_target_and_energy_ext(
                n, d_eff, k_mac, r_max_next,
                _ptr_f64(Z_next), _ptr_f64(M_next), _ptr_f64(V_next), _ptr_i32(r_effs_next),
                _ptr_f64(P_next), _ptr_f64(rho_node), _ptr_f64(R_buf),
            ))
            R_next = R_buf
            r_swapped_flag = True

        energy_now, e_edge_next = _full_energy_with_edge(
            Z_next, W_next, XWg_next, wu_next, we_next, ws_next, P_next, M_next, V_next, r_effs_next, r_max_next,
            precomputed_res_sum=res_sum_next,
        )
        accepted_global = np.isfinite(energy_now) and (energy_now <= energy_prev + 1e-8)
        if not accepted_global:
            global_rejects += 1
            we_next, ws_next, wu_next = we_cur, ws_cur, wu_cur
            Z_next, W_next, XWg_next = Z_cur, W_g, XWg_cur
            P_next, R_next = P_cur, R_cur
            M_next, V_next, r_effs_next, r_max_next = M_cur, V_cur, r_effs_cur, r_max_cur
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

        Q_now, _ = np.linalg.qr(Z_next - np.mean(Z_next, axis=0, keepdims=True), mode="reduced")
        cross_q = Q_now.T @ Q_prev
        sub_delta = float(np.sqrt(max(0.0, 1.0 - float(np.sum(cross_q * cross_q)) / float(d_eff))))
        rel_drop = float((energy_prev - energy_now) / (abs(energy_prev) + 1e-12))
        n_comp = _count_positive_components(n, u_indptr, u_indices, wu_next, lib=lib) if check_connectivity else n_comp0

        traj.append({
            "iter": int(it),
            "energy": float(energy_now),
            "rel_energy_drop": rel_drop,
            "subspace_delta": sub_delta,
            "n_components": n_comp,
            "max_cg_rel_residual": float(max(res_a, res_b)),
            "cg_iters": int(iter_cg_iters),
        })

        we_cur, ws_cur, wu_cur = we_next, ws_next, wu_next
        Z_cur, W_g, XWg_cur, P_cur, R_cur = Z_next, W_next, XWg_next, P_next, R_next
        M_cur, V_cur, r_effs_cur, r_max_cur = M_next, V_next, r_effs_next, r_max_next
        energy_prev = energy_now
        e_edge_cur = e_edge_next
        Q_prev = Q_now

        if return_edge_history:
            Ae_hist.append(sparse.csr_matrix((we_cur.copy(), e_indices.copy(), e_indptr.copy()), shape=(n, n)))
            if has_spatial and ws_cur is not None and s_indices is not None and s_indptr is not None:
                As_hist.append(sparse.csr_matrix((ws_cur.copy(), s_indices.copy(), s_indptr.copy()), shape=(n, n)))

        if abs(rel_drop) < energy_tol and sub_delta < subspace_tol:
            break

    n_comp_final = _count_positive_components(n, u_indptr, u_indices, wu_cur, lib=lib)
    traj[-1]["n_components"] = n_comp_final

    Z_out = _spectral_temper_z(Z_cur, alpha=float(spec_temper_alpha), clip_c=float(spec_temper_clip)) if float(spec_temper_alpha) > 0.0 else Z_cur
    if used_multiscale:
        feature_basis = W_g
        W_gene_out = _polar_orthonormal(_mm_xtz(X_unit, Z_cur))
    else:
        feature_basis = None
        W_gene_out = W_g

    return {
        "Z": Z_out,
        "W_g": W_gene_out,
        "feature_basis": feature_basis,
        "basis_space": "multiscale_feature" if used_multiscale else "gene",
        "A_e_history": Ae_hist if return_edge_history else None,
        "A_s_history": As_hist if return_edge_history else None,
        "trajectory": traj,
        "n_iters_run": int(len(traj) - 1),
        "total_cg_iters": int(total_cg_iters),
        "max_cg_rel_residual": float(max(r["max_cg_rel_residual"] for r in traj)),
        "cg_converged": bool(cg_all_converged),
        "energy_init": float(traj[0]["energy"]),
        "energy_final": float(traj[-1]["energy"]),
        "energy_monotone": bool(all(traj[i]["energy"] <= traj[i - 1]["energy"] + 1e-8 for i in range(1, len(traj)))),
        "n_components_init": int(n_comp0),
        "n_components_final": int(n_comp_final),
        "wall_seconds": float(time.perf_counter() - t0),
        "backend": backend_name,
        "openmp_threads": int(lib.realm_get_max_threads()),
        "edge_accept_rate": float(edge_accepts / edge_attempts) if edge_attempts > 0 else 1.0,
        "p_accept_rate": float(p_accepts / p_attempts) if p_attempts > 0 else 1.0,
        "global_rejects": int(global_rejects),
        "k_macro": int(k_mac),
        "mean_rank": float(np.mean(r_effs_cur)) if (r_effs_cur is not None and len(r_effs_cur) > 0) else 0.0,
        "rho_mac": float(rho_mac),
        "omega_eff": float(omega_eff),
        "g_e_mean": float(g_e_mean),
        "g_s_mean": float(g_s_mean),
        "ms_weights": ms_weights,
        "auto_diag": auto_diag,
    }
