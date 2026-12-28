from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    average_precision_score,
    normalized_mutual_info_score,
    silhouette_score,
)


def _encode_labels(labels: Sequence) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(labels)
    uniques, inv = np.unique(arr, return_inverse=True)
    return inv.astype(np.int64), uniques


def hungarian_align(
    y_true: Sequence, y_pred: Sequence
) -> Tuple[np.ndarray, Dict[int, int]]:
    t_idx, t_uniques = _encode_labels(y_true)
    p_idx, p_uniques = _encode_labels(y_pred)
    n_t = len(t_uniques)
    n_p = len(p_uniques)
    contingency = np.zeros((n_p, n_t), dtype=np.int64)
    np.add.at(contingency, (p_idx, t_idx), 1)
    row_ind, col_ind = linear_sum_assignment(-contingency)
    mapping: Dict[int, int] = {}
    for r, c in zip(row_ind, col_ind):
        mapping[int(r)] = int(c)
    aligned = np.full(len(p_idx), -1, dtype=np.int64)
    for idx, p_val in enumerate(p_idx):
        if int(p_val) in mapping:
            aligned[idx] = mapping[int(p_val)]
    return aligned, mapping


def compute_classification_metrics(
    y_true: Sequence,
    y_pred: Sequence,
    thin_fraction_threshold: float = 0.12,
) -> Dict[str, object]:
    t_idx, t_uniques = _encode_labels(y_true)
    p_idx, p_uniques = _encode_labels(y_pred)
    n_samples = len(t_idx)
    if n_samples == 0:
        raise ValueError("Empty label array passed to compute_classification_metrics")
    n_true = len(t_uniques)
    n_pred = len(p_uniques)
    ari = float(adjusted_rand_score(t_idx, p_idx))
    ami = float(adjusted_mutual_info_score(t_idx, p_idx))
    nmi = float(normalized_mutual_info_score(t_idx, p_idx))
    aligned, _ = hungarian_align(t_idx, p_idx)
    micro_f1 = float(np.mean(aligned == t_idx))

    per_domain: Dict[str, Dict[str, float]] = {}
    recalls: List[float] = []
    f1s: List[float] = []
    ious: List[float] = []
    prevalences: List[Tuple[str, float]] = []

    for c_id, name in enumerate(t_uniques):
        t_mask = t_idx == c_id
        p_mask = aligned == c_id
        tp = int(np.sum(t_mask & p_mask))
        fp = int(np.sum((~t_mask) & p_mask))
        fn = int(np.sum(t_mask & (~p_mask)))
        support = int(np.sum(t_mask))
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        denom_iou = tp + fp + fn
        iou = float(tp / denom_iou) if denom_iou > 0 else 0.0
        prev = float(support / n_samples)
        key = str(name)
        per_domain[key] = {
            "support": float(support),
            "prevalence": prev,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "iou": iou,
        }
        recalls.append(rec)
        f1s.append(f1)
        ious.append(iou)
        prevalences.append((key, prev))

    thin_keys = [k for k, prev in prevalences if prev <= thin_fraction_threshold]
    if not thin_keys:
        ordered = sorted(prevalences, key=lambda x: x[1])
        thin_keys = [k for k, _ in ordered[: min(2, len(ordered))]]

    thin_mean_f1 = float(np.mean([per_domain[k]["f1"] for k in thin_keys]))
    thin_mean_iou = float(np.mean([per_domain[k]["iou"] for k in thin_keys]))
    thin_mean_recall = float(np.mean([per_domain[k]["recall"] for k in thin_keys]))

    return {
        "n_samples": int(n_samples),
        "n_true_domains": int(n_true),
        "n_pred_clusters": int(n_pred),
        "single_cluster_warning": bool(n_pred <= 1),
        "ari": ari,
        "ami": ami,
        "nmi": nmi,
        "micro_f1": micro_f1,
        "macro_f1": float(np.mean(f1s)),
        "balanced_accuracy": float(np.mean(recalls)),
        "mean_iou": float(np.mean(ious)),
        "thin_domain_names": thin_keys,
        "thin_domain_mean_f1": thin_mean_f1,
        "thin_domain_mean_iou": thin_mean_iou,
        "thin_domain_mean_recall": thin_mean_recall,
        "per_domain": per_domain,
    }


def _clean_binary_adjacency(adj: sparse.spmatrix) -> sparse.csr_matrix:
    csr = adj.tocsr().copy()
    csr.setdiag(0)
    csr.eliminate_zeros()
    csr = ((csr + csr.T) > 0).astype(np.int8).tocsr()
    return csr


def _boundary_node_mask(labels: np.ndarray, adj: sparse.csr_matrix) -> np.ndarray:
    rows, cols = adj.nonzero()
    diff = labels[rows] != labels[cols]
    mask = np.zeros(len(labels), dtype=bool)
    mask[rows[diff]] = True
    return mask


def compute_boundary_f1(
    y_true: Sequence,
    y_pred: Sequence,
    ref_adj: sparse.spmatrix,
    hop_tolerance: int = 0,
) -> Dict[str, float]:
    t_idx, _ = _encode_labels(y_true)
    p_idx, _ = _encode_labels(y_pred)
    adj = _clean_binary_adjacency(ref_adj)
    true_b = _boundary_node_mask(t_idx, adj)
    pred_b = _boundary_node_mask(p_idx, adj)
    n_true_b = int(np.sum(true_b))
    n_pred_b = int(np.sum(pred_b))
    if n_true_b == 0 and n_pred_b == 0:
        return {
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "n_true_boundary": 0.0,
            "n_pred_boundary": 0.0,
        }
    if n_true_b == 0 or n_pred_b == 0:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "n_true_boundary": float(n_true_b),
            "n_pred_boundary": float(n_pred_b),
        }
    if hop_tolerance == 0:
        tp = int(np.sum(true_b & pred_b))
        prec = float(tp / n_pred_b)
        rec = float(tp / n_true_b)
    elif hop_tolerance == 1:
        true_dilated = true_b | ((adj @ true_b.astype(np.int8)) > 0)
        pred_dilated = pred_b | ((adj @ pred_b.astype(np.int8)) > 0)
        prec = float(np.sum(pred_b & true_dilated) / n_pred_b)
        rec = float(np.sum(true_b & pred_dilated) / n_true_b)
    else:
        raise ValueError("hop_tolerance must be 0 or 1")
    f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "n_true_boundary": float(n_true_b),
        "n_pred_boundary": float(n_pred_b),
    }


def compute_pas(y_pred: Sequence, ref_adj: sparse.spmatrix) -> float:
    p_idx, _ = _encode_labels(y_pred)
    adj = _clean_binary_adjacency(ref_adj)
    abnormal = 0
    valid = 0
    indptr = adj.indptr
    indices = adj.indices
    for i in range(len(p_idx)):
        nbrs = indices[indptr[i] : indptr[i + 1]]
        if len(nbrs) == 0:
            continue
        valid += 1
        if np.sum(p_idx[nbrs] != p_idx[i]) > (len(nbrs) / 2.0):
            abnormal += 1
    return float(abnormal / valid) if valid > 0 else 0.0


def compute_frozen_graph_cross_boundary_ap(
    edge_scores: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    y_true: Sequence,
    n_null: int = 100,
    seed: int = 11,
) -> Dict[str, float]:
    t_idx, _ = _encode_labels(y_true)
    u = np.asarray(edge_u, dtype=np.int64)
    v = np.asarray(edge_v, dtype=np.int64)
    scores = np.asarray(edge_scores, dtype=np.float64)
    if not np.all(np.isfinite(scores)):
        raise ValueError(
            "Non-finite edge scores passed to compute_frozen_graph_cross_boundary_ap"
        )
    cross_true = (t_idx[u] != t_idx[v]).astype(np.int64)
    prevalence = float(np.mean(cross_true))
    if prevalence <= 0.0 or prevalence >= 1.0:
        return {
            "ap_obs": float("nan"),
            "ap_null_mean": float("nan"),
            "ap_null_std": float("nan"),
            "ap_delta": float("nan"),
            "cross_edge_prevalence": prevalence,
        }
    ap_obs = float(average_precision_score(cross_true, scores))
    rng = np.random.default_rng(seed)
    null_aps = np.empty(n_null, dtype=np.float64)
    for b in range(n_null):
        perm_scores = rng.permutation(scores)
        null_aps[b] = float(average_precision_score(cross_true, perm_scores))
    null_mean = float(np.mean(null_aps))
    null_std = float(np.std(null_aps))
    return {
        "ap_obs": ap_obs,
        "ap_null_mean": null_mean,
        "ap_null_std": null_std,
        "ap_delta": float(ap_obs - null_mean),
        "cross_edge_prevalence": prevalence,
    }


def compute_mcr2_delta_r(
    Z: np.ndarray,
    assignments: np.ndarray,
    eps2: float = 0.5,
) -> Dict[str, float]:
    Z_arr = np.asarray(Z, dtype=np.float64)
    n, d = Z_arr.shape
    norms = np.linalg.norm(Z_arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    Z_unit = Z_arr / norms
    assign = np.asarray(assignments)
    if assign.ndim == 1:
        idx, uniques = _encode_labels(assign)
        P = np.zeros((n, len(uniques)), dtype=np.float64)
        P[np.arange(n), idx] = 1.0
    else:
        P = np.asarray(assign, dtype=np.float64)
    eye_d = np.eye(d, dtype=np.float64)
    cov_total = (d / (n * eps2)) * (Z_unit.T @ Z_unit)
    sign_t, logdet_t = np.linalg.slogdet(eye_d + cov_total)
    r_total = 0.5 * float(logdet_t) if sign_t > 0 else float("nan")
    r_comp = 0.0
    for c in range(P.shape[1]):
        w = P[:, c]
        tr_c = float(np.sum(w))
        if tr_c <= 1e-12:
            continue
        Z_w = Z_unit * np.sqrt(w)[:, None]
        cov_c = (d / (tr_c * eps2)) * (Z_w.T @ Z_w)
        sign_c, logdet_c = np.linalg.slogdet(eye_d + cov_c)
        if sign_c <= 0:
            return {
                "r_total": r_total,
                "r_compressed": float("nan"),
                "mcr2_delta_r": float("nan"),
                "mcr2_eps2": float(eps2),
            }
        r_comp += (tr_c / (2.0 * n)) * float(logdet_c)
    return {
        "r_total": r_total,
        "r_compressed": float(r_comp),
        "mcr2_delta_r": float(r_total - r_comp),
        "mcr2_eps2": float(eps2),
    }


def compute_embedding_silhouette(
    Z: np.ndarray,
    labels: Sequence,
    metric: str = "cosine",
    max_samples: int = 5000,
    seed: int = 11,
) -> float:
    idx, uniques = _encode_labels(labels)
    if len(uniques) < 2 or len(uniques) >= len(idx):
        return float("nan")
    Z_arr = np.asarray(Z, dtype=np.float64)
    if len(idx) > max_samples:
        rng = np.random.default_rng(seed)
        sub = rng.choice(len(idx), size=max_samples, replace=False)
        Z_arr = Z_arr[sub]
        idx = idx[sub]
        if len(np.unique(idx)) < 2:
            return float("nan")
    return float(silhouette_score(Z_arr, idx, metric=metric))


def donor_paired_bootstrap(
    values_a: Sequence[float],
    values_b: Sequence[float],
    donor_ids: Sequence,
    n_boot: int = 2000,
    seed: int = 11,
) -> Dict[str, float]:
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    donors = np.asarray(donor_ids)
    uniq_donors = np.unique(donors)
    donor_deltas = np.empty(len(uniq_donors), dtype=np.float64)
    for i, d_id in enumerate(uniq_donors):
        mask = donors == d_id
        donor_deltas[i] = float(np.mean(a[mask]) - np.mean(b[mask]))
    point_est = float(np.mean(donor_deltas))
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    m = len(donor_deltas)
    for k in range(n_boot):
        sample = rng.integers(0, m, size=m)
        boot_means[k] = float(np.mean(donor_deltas[sample]))
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n_donors": int(m),
        "donor_equal_delta": point_est,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
    }


def evaluate_prediction_bundle(
    y_true: Sequence,
    y_pred: Sequence,
    Z: np.ndarray,
    ref_adj: Optional[sparse.spmatrix] = None,
    contiguous_domains: bool = False,
    thin_fraction_threshold: float = 0.12,
    mcr2_eps2: float = 0.5,
    seed: int = 11,
) -> Dict[str, object]:
    out = compute_classification_metrics(
        y_true, y_pred, thin_fraction_threshold=thin_fraction_threshold
    )
    out["silhouette_cosine"] = compute_embedding_silhouette(
        Z, y_pred, metric="cosine", seed=seed
    )
    out.update(compute_mcr2_delta_r(Z, np.asarray(y_pred), eps2=mcr2_eps2))
    if ref_adj is not None:
        b0 = compute_boundary_f1(y_true, y_pred, ref_adj, hop_tolerance=0)
        b1 = compute_boundary_f1(y_true, y_pred, ref_adj, hop_tolerance=1)
        out["boundary_f1_hop0"] = b0["f1"]
        out["boundary_precision_hop0"] = b0["precision"]
        out["boundary_recall_hop0"] = b0["recall"]
        out["boundary_f1_hop1"] = b1["f1"]
        out["boundary_precision_hop1"] = b1["precision"]
        out["boundary_recall_hop1"] = b1["recall"]
        if contiguous_domains:
            out["pas"] = compute_pas(y_pred, ref_adj)
        else:
            out["pas"] = None
    return out
