from typing import Dict, Optional, Sequence, Tuple
import igraph as ig
import leidenalg
import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors


def _build_igraph_from_embedding(Z: np.ndarray, n_neighbors: int = 15) -> ig.Graph:
    n = Z.shape[0]
    k = min(n_neighbors, max(2, n - 1))
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(Z)
    dists, indices = nn.kneighbors(Z)
    sigma = np.median(dists[:, 1:]) + 1e-12
    edge_weights: Dict[Tuple[int, int], float] = {}
    for i in range(n):
        for pos in range(1, k + 1):
            j = int(indices[i, pos])
            if i == j:
                continue
            w = float(np.exp(-((dists[i, pos] / sigma) ** 2)))
            key = (i, j) if i < j else (j, i)
            if key in edge_weights:
                edge_weights[key] = 0.5 * (edge_weights[key] + w)
            else:
                edge_weights[key] = w
    edges = list(edge_weights.keys())
    weights = [edge_weights[e] for e in edges]
    g = ig.Graph(n=n, edges=edges, directed=False)
    g.es["weight"] = weights
    return g


def cluster_embedding(
    Z: np.ndarray,
    mode: str = "leiden_estimated_k",
    n_clusters: Optional[int] = None,
    seed: int = 11,
    resolution_grid: Sequence[float] = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2),
    n_neighbors: int = 15,
) -> Tuple[np.ndarray, Dict[str, object]]:
    Z_arr = np.asarray(Z, dtype=np.float64)
    n = Z_arr.shape[0]
    if mode == "leiden_estimated_k":
        g = _build_igraph_from_embedding(Z_arr, n_neighbors=n_neighbors)
        best_labels = np.zeros(n, dtype=np.int64)
        best_score = -2.0
        best_res = float(resolution_grid[0])
        sub_idx = np.arange(n)
        if n > 2000:
            rng = np.random.default_rng(seed)
            sub_idx = rng.choice(n, size=2000, replace=False)
        for res in resolution_grid:
            part = leidenalg.find_partition(
                g,
                leidenalg.RBConfigurationVertexPartition,
                weights="weight",
                resolution_parameter=float(res),
                seed=int(seed),
            )
            cand = np.asarray(part.membership, dtype=np.int64)
            n_u = len(np.unique(cand[sub_idx]))
            if n_u < 2 or n_u >= len(sub_idx):
                score = -1.5
            else:
                score = float(
                    silhouette_score(Z_arr[sub_idx], cand[sub_idx], metric="cosine")
                )
            if score > best_score:
                best_score = score
                best_labels = cand
                best_res = float(res)
        return best_labels, {
            "head": "leiden_estimated_k",
            "selected_resolution": best_res,
            "unsupervised_silhouette": best_score,
            "n_clusters_found": int(len(np.unique(best_labels))),
        }
    if mode == "gmm_oracle_k":
        if n_clusters is None or n_clusters < 1:
            raise ValueError("n_clusters must be provided for gmm_oracle_k")
        k_eff = min(int(n_clusters), n)
        gmm = GaussianMixture(
            n_components=k_eff,
            covariance_type="diag",
            n_init=5,
            reg_covar=1e-5,
            random_state=int(seed),
        )
        labels = gmm.fit_predict(Z_arr).astype(np.int64)
        return labels, {
            "head": "gmm_oracle_k",
            "n_clusters_requested": int(n_clusters),
            "n_clusters_found": int(len(np.unique(labels))),
        }
    if mode == "leiden_matched_k":
        if n_clusters is None or n_clusters < 1:
            raise ValueError("n_clusters must be provided for leiden_matched_k")
        target_k = min(int(n_clusters), n)
        g = _build_igraph_from_embedding(Z_arr, n_neighbors=n_neighbors)
        lo, hi = 0.02, 4.0
        best_labels = np.zeros(n, dtype=np.int64)
        best_res = 1.0
        best_diff = 10**9
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            part = leidenalg.find_partition(
                g,
                leidenalg.RBConfigurationVertexPartition,
                weights="weight",
                resolution_parameter=float(mid),
                seed=int(seed),
            )
            cand = np.asarray(part.membership, dtype=np.int64)
            k_found = int(len(np.unique(cand)))
            diff = abs(k_found - target_k)
            if diff < best_diff:
                best_diff = diff
                best_labels = cand
                best_res = float(mid)
            if k_found == target_k:
                break
            if k_found < target_k:
                lo = mid
            else:
                hi = mid
        return best_labels, {
            "head": "leiden_matched_k",
            "selected_resolution": best_res,
            "n_clusters_requested": int(n_clusters),
            "n_clusters_found": int(len(np.unique(best_labels))),
        }
    if mode == "leiden_exact_k":
        if n_clusters is None or n_clusters < 1:
            raise ValueError("n_clusters must be provided for leiden_exact_k")
        target_k = min(int(n_clusters), n)
        g = _build_igraph_from_embedding(Z_arr, n_neighbors=n_neighbors)
        lo_log, hi_log = -5.0, 1.0
        best_labels = np.zeros(n, dtype=np.int64)
        best_res = 0.5
        best_diff = 10**9
        for _ in range(24):
            mid_log = 0.5 * (lo_log + hi_log)
            mid = float(10.0**mid_log)
            part = leidenalg.find_partition(
                g,
                leidenalg.RBConfigurationVertexPartition,
                weights="weight",
                resolution_parameter=mid,
                seed=int(seed),
            )
            cand = np.asarray(part.membership, dtype=np.int64)
            k_found = int(len(np.unique(cand)))
            diff = abs(k_found - target_k)
            if diff < best_diff or (
                diff == best_diff
                and k_found >= target_k
                and int(len(np.unique(best_labels))) < target_k
            ):
                best_diff = diff
                best_labels = cand
                best_res = mid
            if k_found == target_k:
                break
            if k_found < target_k:
                lo_log = mid_log
            else:
                hi_log = mid_log
        post_action = "none"
        uniq = np.unique(best_labels)
        if len(uniq) > target_k:
            post_action = "ward_centroid_merge"
            centroids = np.vstack(
                [np.mean(Z_arr[best_labels == u], axis=0) for u in uniq]
            )
            agg = AgglomerativeClustering(
                n_clusters=target_k, linkage="ward"
            ).fit_predict(centroids)
            remap = {int(u): int(agg[i]) for i, u in enumerate(uniq)}
            best_labels = np.array([remap[int(v)] for v in best_labels], dtype=np.int64)
        elif len(uniq) < target_k:
            post_action = "kmeans_split"
            cur = best_labels.copy()
            while len(np.unique(cur)) < target_k:
                vals, cnts = np.unique(cur, return_counts=True)
                largest = vals[int(np.argmax(cnts))]
                idx = np.where(cur == largest)[0]
                if len(idx) < 2:
                    break
                sub = KMeans(
                    n_clusters=2, n_init=10, random_state=int(seed)
                ).fit_predict(Z_arr[idx])
                if np.all(sub == sub[0]):
                    half = len(idx) // 2
                    if half < 1:
                        break
                    new_id = int(np.max(cur)) + 1
                    cur[idx[half:]] = new_id
                else:
                    new_id = int(np.max(cur)) + 1
                    cur[idx[sub == 1]] = new_id
            best_labels = cur
        _, inv = np.unique(best_labels, return_inverse=True)
        best_labels = inv.astype(np.int64)
        return best_labels, {
            "head": "leiden_exact_k",
            "selected_resolution": best_res,
            "post_action": post_action,
            "n_clusters_requested": int(n_clusters),
            "n_clusters_found": int(len(np.unique(best_labels))),
        }
    if mode == "kmeans_oracle_k":
        if n_clusters is None or n_clusters < 1:
            raise ValueError("n_clusters must be provided for kmeans_oracle_k")
        k_eff = min(int(n_clusters), n)
        km = KMeans(n_clusters=k_eff, n_init=15, random_state=int(seed))
        labels = km.fit_predict(Z_arr).astype(np.int64)
        return labels, {
            "head": "kmeans_oracle_k",
            "n_clusters_requested": int(n_clusters),
            "n_clusters_found": int(len(np.unique(labels))),
        }
    raise ValueError(f"Unsupported clustering head mode: {mode}")
