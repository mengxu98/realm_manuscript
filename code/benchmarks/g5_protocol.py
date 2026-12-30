import igraph as ig
import leidenalg
import numba
import numpy as np
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from umap.umap_ import compute_membership_strengths, smooth_knn_dist

_smooth = numba.njit(fastmath=False)(
    getattr(smooth_knn_dist, "py_func", smooth_knn_dist)
)

AUTO_GRID = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2)
SCAN_GRID = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0)
G5_VERSION = "g5-strict"
HEADS = ("auto_leiden", "exact_leiden", "gmm_oracle_k", "kmeans_oracle_k")


def csr_to_igraph(A):
    u = sparse.triu(A, k=1).tocoo()
    g = ig.Graph(
        n=A.shape[0], edges=list(zip(u.row.tolist(), u.col.tolist())), directed=False
    )
    g.es["weight"] = u.data.astype(float).tolist()
    return g


def neighbors(Z, k=15):
    z = np.asarray(Z, dtype=np.float64)
    if z.ndim != 2 or not len(z) or not np.isfinite(z).all() or k < 1:
        raise ValueError("Expected a finite nonempty embedding and positive k")
    n = len(z)
    count = min(int(k), n - 1)
    nn = NearestNeighbors(n_neighbors=count + 1, metric="euclidean", n_jobs=1).fit(z)
    distances, indices = nn.kneighbors(z)
    for i in np.flatnonzero(indices[:, 0] != np.arange(n)):
        take = np.flatnonzero(indices[i] != i)[:count]
        indices[i, 1:] = indices[i, take]
        distances[i, 1:] = distances[i, take]
        indices[i, 0] = i
    distances[:, 0] = 0.0
    return distances, indices


def bandwidths(distances):
    sigmas, rhos = _smooth(
        np.asarray(distances, dtype=np.float32), float(distances.shape[1] - 1)
    )
    if not np.isfinite(sigmas).all() or not np.isfinite(rhos).all():
        raise FloatingPointError("Non-finite UMAP bandwidth or local offset")
    return sigmas, rhos


def fuzzy_from_neighbors(Z, distances, indices):
    z = np.asarray(Z, dtype=np.float64)
    if len(z) < 3:
        g = ig.Graph(n=len(z), edges=[(0, 1)] if len(z) == 2 else [], directed=False)
        g.es["weight"] = [1.0] * g.ecount()
        return g
    d = np.ascontiguousarray(distances, dtype=np.float32)
    sigmas, rhos = bandwidths(d)
    rows, cols, vals, _ = compute_membership_strengths(indices, d, sigmas, rhos, False)
    if not np.isfinite(vals).all():
        raise FloatingPointError("Non-finite UMAP membership weight")
    directed = sparse.coo_matrix((vals, (rows, cols)), shape=(len(z), len(z)))
    directed.eliminate_zeros()
    reverse = directed.transpose()
    weights = directed + reverse - directed.multiply(reverse)
    sym = (0.5 * (weights + weights.T)).tocsr()
    sym.eliminate_zeros()
    return csr_to_igraph(sym)


def fuzzy_graph(Z, n_neighbors=15, seed=11):
    return fuzzy_from_neighbors(Z, *neighbors(Z, n_neighbors))


def build_graphs_from_embedding(Z, seed=11, k=15):
    Z = np.asarray(Z, dtype=np.float64)
    n = Z.shape[0]
    dists, indices = neighbors(Z, k)
    k_eff = indices.shape[1] - 1
    if n < 3:
        g = fuzzy_from_neighbors(Z, dists, indices)
        return {
            name: g.copy()
            for name in (
                "G1_global_avg",
                "G2_locbw_avg",
                "G3_global_rownorm",
                "G4_locbw_rownorm",
                "G5_umap_fuzzy",
                "G6_unweighted",
            )
        }
    d_nbr = dists[:, 1:]
    idx_nbr = indices[:, 1:]

    rows = np.repeat(np.arange(n, dtype=np.int64), k_eff)
    cols = idx_nbr.reshape(-1).astype(np.int64)
    d_flat = d_nbr.reshape(-1)
    valid = rows != cols
    r_v, c_v, d_v = rows[valid], cols[valid], d_flat[valid]

    sigma_glob = float(np.median(d_nbr)) + 1e-12
    w_glob = np.exp(-((d_v / sigma_glob) ** 2))

    pos = d_nbr[d_nbr > 0]
    g_med = max(float(np.median(pos)) if len(pos) > 0 else 1.0, 1e-8)
    k_loc = max(0, min(k_eff - 1, k_eff // 2))
    sigma_i = np.where(d_nbr[:, k_loc] > 1e-8, d_nbr[:, k_loc], g_med)
    denom = np.maximum(sigma_i[r_v] * sigma_i[c_v], 1e-16)
    w_loc = np.maximum(np.exp(-((d_v * d_v) / denom)), 1e-8)

    def _avg_union(weights):
        ew = {}
        for i, j, w in zip(r_v.tolist(), c_v.tolist(), weights.tolist()):
            key = (i, j) if i < j else (j, i)
            if key in ew:
                ew[key] = 0.5 * (ew[key] + w)
            else:
                ew[key] = w
        edges = list(ew.keys())
        g = ig.Graph(n=n, edges=edges, directed=False)
        g.es["weight"] = [ew[e] for e in edges]
        return g

    def _rownorm_sym(weights):
        A = sparse.csr_matrix((weights, (r_v, c_v)), shape=(n, n))
        A = (0.5 * (A + A.T)).tocsr()
        A.eliminate_zeros()
        rs = np.asarray(A.sum(axis=1)).ravel()
        inv = np.divide(1.0, rs, out=np.zeros_like(rs), where=rs > 1e-12)
        A = (sparse.diags(inv) @ A).tocsr()
        A = (0.5 * (A + A.T)).tocsr()
        A.data = np.maximum(A.data, 1e-8)
        return csr_to_igraph(A)

    g1 = _avg_union(w_glob)
    g2 = _avg_union(w_loc)
    g3 = _rownorm_sym(np.maximum(w_glob, 1e-8))
    g4 = _rownorm_sym(w_loc)

    g5 = fuzzy_from_neighbors(Z, dists, indices)

    g6 = _avg_union(np.ones_like(w_glob))

    return {
        "G1_global_avg": g1,
        "G2_locbw_avg": g2,
        "G3_global_rownorm": g3,
        "G4_locbw_rownorm": g4,
        "G5_umap_fuzzy": g5,
        "G6_unweighted": g6,
    }


def partition(g, res, seed):
    if g.vcount() == 1:
        return np.zeros(1, dtype=np.int64)
    part = leidenalg.find_partition(
        g,
        leidenalg.RBConfigurationVertexPartition,
        weights="weight",
        resolution_parameter=float(res),
        seed=int(seed),
    )
    return np.asarray(part.membership, dtype=np.int64)


def leiden_auto_unified(g, Z_ref, seed, resolutions=AUTO_GRID, partitions=None):
    Z_arr = np.asarray(Z_ref, dtype=np.float64)
    n = Z_arr.shape[0]
    sub = (
        np.random.default_rng(int(seed)).choice(n, 2000, replace=False)
        if n > 2000
        else np.arange(n)
    )
    best_labels = np.zeros(n, dtype=np.int64)
    best_score = -2.0
    best_res = float(resolutions[0])
    for res in resolutions:
        cand = partition(g, res, seed) if partitions is None else partitions[res]
        n_u = len(np.unique(cand[sub]))
        score = (
            float(silhouette_score(Z_arr[sub], cand[sub], metric="cosine"))
            if (1 < n_u < len(sub))
            else -1.5
        )
        if score > best_score:
            best_score = score
            best_labels = cand
            best_res = float(res)
    return best_labels, best_res, best_score


def leiden_exact_unified(g, Z_ref, k_target, seed):
    Z_arr = np.asarray(Z_ref, dtype=np.float64)
    n = Z_arr.shape[0]
    target_k = min(int(k_target), n)
    lo_log, hi_log = -5.0, 1.0
    best_labels = np.zeros(n, dtype=np.int64)
    best_res = 0.5
    best_diff = 10**9
    for _ in range(24):
        mid_log = 0.5 * (lo_log + hi_log)
        mid = float(10.0**mid_log)
        cand = partition(g, mid, seed)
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
    raw_k = int(len(np.unique(best_labels)))
    post_action = "none"
    uniq = np.unique(best_labels)
    if len(uniq) > target_k:
        post_action = "ward_centroid_merge"
        centroids = np.vstack([np.mean(Z_arr[best_labels == u], axis=0) for u in uniq])
        agg = AgglomerativeClustering(n_clusters=target_k, linkage="ward").fit_predict(
            centroids
        )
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
            sub = KMeans(n_clusters=2, n_init=10, random_state=int(seed)).fit_predict(
                Z_arr[idx]
            )
            if np.all(sub == sub[0]):
                half = len(idx) // 2
                if half < 1:
                    break
                cur[idx[half:]] = int(np.max(cur)) + 1
            else:
                cur[idx[sub == 1]] = int(np.max(cur)) + 1
        best_labels = cur
    _, inv = np.unique(best_labels, return_inverse=True)
    return inv.astype(np.int64), post_action, best_res, raw_k


def oracle_labels(Z, target_k, seed, head):
    z = np.asarray(Z, dtype=np.float64)
    k = min(len(z), int(target_k))
    if head not in HEADS[2:] or k < 1:
        raise ValueError((head, target_k))
    if k == 1:
        return np.zeros(len(z), dtype=np.int64)
    if head == "gmm_oracle_k":
        model = GaussianMixture(
            n_components=k,
            covariance_type="diag",
            n_init=5,
            reg_covar=1e-5,
            random_state=int(seed),
        )
    else:
        model = KMeans(n_clusters=k, n_init=15, random_state=int(seed))
    return model.fit_predict(z).astype(np.int64)


def predict(Z, graph, head, seed, target_k=None, partitions=None):
    if head == "auto_leiden":
        pred, res, sil = leiden_auto_unified(graph, Z, seed, partitions=partitions)
        return pred, len(np.unique(pred)), res, sil, "none"
    if head == "exact_leiden":
        pred, post, res, raw = leiden_exact_unified(graph, Z, target_k, seed)
        return pred, raw, res, np.nan, post
    pred = oracle_labels(Z, target_k, seed, head)
    return pred, len(np.unique(pred)), np.nan, np.nan, "none"


def named_head(Z, graph, mode, target_k, seed):
    head = {"leiden_estimated_k": "auto_leiden", "leiden_exact_k": "exact_leiden"}.get(
        mode, mode
    )
    pred, raw, res, sil, post = predict(Z, graph, head, seed, target_k)
    return pred, dict(
        n_clusters_found=len(np.unique(pred)),
        raw_k=raw,
        res=res,
        sil=sil,
        post_action=post,
    )
