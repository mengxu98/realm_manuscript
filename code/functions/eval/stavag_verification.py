from typing import Dict
import numpy as np
from scipy import sparse
from sklearn.metrics import roc_auc_score


def evaluate_stavag_heldout_boundaries(
    X_heldout: np.ndarray,
    y_pred: np.ndarray,
    ref_adj: sparse.csr_matrix,
) -> Dict[str, float]:
    Y = np.asarray(X_heldout, dtype=np.float64)
    n, m = Y.shape
    if m == 0 or n < 5:
        return {
            "stavag_boundary_contrast": float("nan"),
            "stavag_boundary_auroc": float("nan"),
            "stavag_variance_r2": float("nan"),
            "stavag_n_genes": int(m),
        }

    Yc = Y - np.mean(Y, axis=0, keepdims=True)
    std = np.std(Yc, axis=0, keepdims=True)
    keep = std.ravel() > 1e-8
    if int(np.sum(keep)) == 0:
        return {
            "stavag_boundary_contrast": float("nan"),
            "stavag_boundary_auroc": float("nan"),
            "stavag_variance_r2": float("nan"),
            "stavag_n_genes": 0,
        }
    Yz = Yc[:, keep] / std[:, keep]

    total_ss = float(np.sum(Yz * Yz)) + 1e-12
    yp = np.asarray(y_pred)
    uniques = np.unique(yp)
    between_ss = 0.0
    for c in uniques:
        idx = yp == c
        cnt = int(np.sum(idx))
        if cnt > 0:
            mu_c = np.mean(Yz[idx], axis=0)
            between_ss += cnt * float(np.sum(mu_c * mu_c))
    r2 = float(between_ss / total_ss)
    k_u = int(len(uniques))
    adj_r2 = float(1.0 - (1.0 - r2) * (n - 1) / max(n - k_u, 1)) if k_u < n else 0.0

    Yn = Yz / (np.linalg.norm(Yz, axis=1, keepdims=True) + 1e-12)
    triu = sparse.triu(ref_adj, k=1).tocoo()
    u = triu.row
    v = triu.col
    if len(u) == 0:
        return {
            "stavag_boundary_contrast": float("nan"),
            "stavag_boundary_auroc": float("nan"),
            "stavag_variance_r2": r2,
            "stavag_n_genes": int(np.sum(keep)),
        }
    edge_dist = 1.0 - np.sum(Yn[u] * Yn[v], axis=1)
    is_bnd = (yp[u] != yp[v]).astype(np.int64)
    n_bnd = int(np.sum(is_bnd))
    if n_bnd == 0 or n_bnd == len(is_bnd):
        contrast = 0.0
        auroc = 0.5
    else:
        contrast = float(
            np.mean(edge_dist[is_bnd == 1]) - np.mean(edge_dist[is_bnd == 0])
        )
        auroc = float(roc_auc_score(is_bnd, edge_dist))

    return {
        "stavag_boundary_contrast": contrast,
        "stavag_boundary_auroc": auroc,
        "stavag_variance_r2": r2,
        "stavag_adj_r2": adj_r2,
        "stavag_n_genes": int(np.sum(keep)),
    }
