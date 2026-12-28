#!/usr/bin/env python3
"""Unified UMAP fuzzy 15-NN (G5) benchmark runner using the official py-realm package."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import anndata as ad
import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    normalized_mutual_info_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture

import realm as realm_pkg


def _require_official_py_realm() -> str:
    ver = getattr(realm_pkg, "__version__", None)
    fn = getattr(realm_pkg, "realm", None)
    if ver is None or fn is None:
        raise RuntimeError(
            "Imported 'realm' is not the official py-realm package (check that code/methods is not shadowing py-realm on PYTHONPATH). "
            "Install py-realm via: pip install git+https://github.com/mengxu98/py-realm.git"
        )
    return str(ver)


def _umap_fuzzy_igraph(
    Z: np.ndarray, n_neighbors: int = 15, seed: int = 11
) -> ig.Graph:
    tmp = ad.AnnData(X=np.asarray(Z, dtype=np.float32))
    k_eff = min(int(n_neighbors), max(2, tmp.n_obs - 1))
    sc.pp.neighbors(
        tmp, n_neighbors=k_eff, use_rep="X", metric="euclidean", random_state=int(seed)
    )
    conn = tmp.obsp["connectivities"].tocsr()
    conn = (0.5 * (conn + conn.T)).tocoo()
    mask = conn.row < conn.col
    edges = list(zip(conn.row[mask].tolist(), conn.col[mask].tolist()))
    weights = conn.data[mask].astype(float).tolist()
    g = ig.Graph(n=tmp.n_obs, edges=edges, directed=False)
    g.es["weight"] = weights
    return g


def _leiden_auto(
    Z: np.ndarray,
    g: ig.Graph,
    seed: int = 11,
    resolutions: Sequence[float] = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2),
) -> Tuple[np.ndarray, float, float]:
    n = Z.shape[0]
    sub_idx = np.arange(n)
    if n > 2000:
        sub_idx = np.random.default_rng(int(seed)).choice(n, size=2000, replace=False)
    best_labels = np.zeros(n, dtype=np.int64)
    best_score = -2.0
    best_res = float(resolutions[0])
    for res in resolutions:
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
            score = float(silhouette_score(Z[sub_idx], cand[sub_idx], metric="cosine"))
        if score > best_score:
            best_score = score
            best_labels = cand
            best_res = float(res)
    return best_labels, best_res, best_score


def _leiden_exact_k(
    Z: np.ndarray,
    g: ig.Graph,
    target_k: int,
    seed: int = 11,
) -> Tuple[np.ndarray, int, float, str]:
    n = Z.shape[0]
    k_req = min(int(target_k), n)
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
        diff = abs(k_found - k_req)
        if diff < best_diff or (
            diff == best_diff
            and k_found >= k_req
            and int(len(np.unique(best_labels))) < k_req
        ):
            best_diff = diff
            best_labels = cand
            best_res = mid
        if k_found == k_req:
            break
        if k_found < k_req:
            lo_log = mid_log
        else:
            hi_log = mid_log
    raw_k = int(len(np.unique(best_labels)))
    post = "none"
    uniq = np.unique(best_labels)
    if len(uniq) > k_req:
        post = "ward_centroid_merge"
        centroids = np.vstack([np.mean(Z[best_labels == u], axis=0) for u in uniq])
        agg = AgglomerativeClustering(n_clusters=k_req, linkage="ward").fit_predict(
            centroids
        )
        remap = {int(u): int(agg[i]) for i, u in enumerate(uniq)}
        best_labels = np.array([remap[int(v)] for v in best_labels], dtype=np.int64)
    elif len(uniq) < k_req:
        post = "kmeans_split"
        cur = best_labels.copy()
        while len(np.unique(cur)) < k_req:
            vals, cnts = np.unique(cur, return_counts=True)
            largest = vals[int(np.argmax(cnts))]
            idx = np.where(cur == largest)[0]
            if len(idx) < 2:
                break
            sub = KMeans(n_clusters=2, n_init=10, random_state=int(seed)).fit_predict(
                Z[idx]
            )
            new_id = int(np.max(cur)) + 1
            if np.all(sub == sub[0]):
                cur[idx[len(idx) // 2 :]] = new_id
            else:
                cur[idx[sub == 1]] = new_id
        best_labels = cur
    _, inv = np.unique(best_labels, return_inverse=True)
    return inv.astype(np.int64), raw_k, best_res, post


def _spatial_adj(coords: np.ndarray) -> sparse.csr_matrix:
    n = coords.shape[0]
    tree = cKDTree(coords)
    dists, _ = tree.query(coords, k=min(2, n))
    med_nn = float(np.median(dists[:, 1])) if n > 1 else 1.0
    pairs = tree.query_pairs(r=1.35 * max(med_nn, 1e-8), output_type="ndarray")
    if len(pairs) == 0:
        return sparse.csr_matrix((n, n), dtype=np.int8)
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    data = np.ones(len(rows), dtype=np.int8)
    return sparse.csr_matrix((data, (rows, cols)), shape=(n, n))


def _partition_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    adj: Optional[sparse.csr_matrix],
) -> Dict[str, object]:
    _, t_idx = np.unique(y_true, return_inverse=True)
    _, p_idx = np.unique(y_pred, return_inverse=True)
    n = len(t_idx)
    k_true = int(t_idx.max() + 1)
    k_pred = int(p_idx.max() + 1)
    cont = np.zeros((k_pred, k_true), dtype=np.int64)
    np.add.at(cont, (p_idx, t_idx), 1)
    row_ind, col_ind = linear_sum_assignment(-cont)
    mapping = {int(r): int(c) for r, c in zip(row_ind, col_ind)}
    aligned = np.array([mapping.get(int(p), -1) for p in p_idx], dtype=np.int64)

    f1s = np.zeros(k_true, dtype=np.float64)
    prevs = np.zeros(k_true, dtype=np.float64)
    for c in range(k_true):
        tm = t_idx == c
        pm = aligned == c
        tp = int(np.sum(tm & pm))
        fp = int(np.sum((~tm) & pm))
        fn = int(np.sum(tm & (~pm)))
        denom = 2 * tp + fp + fn
        f1s[c] = (2.0 * tp / denom) if denom > 0 else 0.0
        prevs[c] = float(np.sum(tm)) / float(n)

    strict12_mask = prevs <= 0.12
    rare5_mask = prevs <= 0.05
    strict12 = float(np.mean(f1s[strict12_mask])) if np.any(strict12_mask) else np.nan
    rare5 = float(np.mean(f1s[rare5_mask])) if np.any(rare5_mask) else np.nan
    legacy12 = (
        strict12
        if np.isfinite(strict12)
        else float(np.mean(f1s[np.argsort(prevs)[: min(2, k_true)]]))
    )

    # Conditional split & merge entropies in nats
    p_joint = cont / float(n)
    p_y = p_joint.sum(axis=0)
    p_c = p_joint.sum(axis=1)
    split_ent = 0.0
    for y in range(k_true):
        if p_y[y] > 0:
            col = p_joint[:, y] / p_y[y]
            col = col[col > 0]
            split_ent += p_y[y] * float(-np.sum(col * np.log(col)))
    merge_ent = 0.0
    for c in range(k_pred):
        if p_c[c] > 0:
            row = p_joint[c, :] / p_c[c]
            row = row[row > 0]
            merge_ent += p_c[c] * float(-np.sum(row * np.log(row)))

    large_mask = prevs > 0.12
    large_kept = (
        float(
            np.mean(
                [
                    cont[:, y].max() / max(1, cont[:, y].sum())
                    for y in np.where(large_mask)[0]
                ]
            )
        )
        if np.any(large_mask)
        else np.nan
    )

    false_cut = missed_cut = cut_f1 = island_iou = island_hit = np.nan
    n_islands = 0
    if adj is not None and adj.nnz > 0:
        coo = sparse.triu(adj, k=1).tocoo()
        u, v = coo.row, coo.col
        true_cut = t_idx[u] != t_idx[v]
        pred_cut = p_idx[u] != p_idx[v]
        same_true = ~true_cut
        false_cut = float(np.mean(pred_cut[same_true])) if np.any(same_true) else 0.0
        missed_cut = float(np.mean(~pred_cut[true_cut])) if np.any(true_cut) else 0.0
        tp_b = int(np.sum(true_cut & pred_cut))
        fp_b = int(np.sum((~true_cut) & pred_cut))
        fn_b = int(np.sum(true_cut & (~pred_cut)))
        cut_f1 = (
            (2.0 * tp_b / (2 * tp_b + fp_b + fn_b))
            if (2 * tp_b + fp_b + fn_b) > 0
            else 0.0
        )

        ious = []
        same_pred = ~pred_cut
        p_adj = sparse.coo_matrix(
            (np.ones(int(np.sum(same_pred))), (u[same_pred], v[same_pred])),
            shape=(n, n),
        )
        p_adj = (p_adj + p_adj.T).tocsr()
        _, p_comp = connected_components(p_adj, directed=False)
        for y in range(k_true):
            idx = np.where(t_idx == y)[0]
            if len(idx) < 5:
                continue
            sub_adj = adj[idx][:, idx]
            n_comp, comp = connected_components(sub_adj, directed=False)
            for cid in range(n_comp):
                c_nodes = idx[comp == cid]
                if 5 <= len(c_nodes) <= int(math.floor(0.05 * n)):
                    n_islands += 1
                    c_mask = np.zeros(n, dtype=bool)
                    c_mask[c_nodes] = True
                    best = 0.0
                    for pc in np.unique(p_comp[c_nodes]):
                        pm = p_comp == pc
                        inter = int(np.sum(c_mask & pm))
                        union = int(np.sum(c_mask | pm))
                        if union > 0:
                            best = max(best, inter / float(union))
                    ious.append(best)
        if ious:
            island_iou = float(np.mean(ious))
            island_hit = float(np.mean([x >= 0.5 for x in ious]))

    return dict(
        k=k_pred,
        k_true=k_true,
        k_error=abs(k_pred - k_true),
        macro=float(np.mean(f1s)),
        ari=float(adjusted_rand_score(t_idx, p_idx)),
        nmi=float(normalized_mutual_info_score(t_idx, p_idx)),
        legacy12=legacy12,
        strict12=strict12,
        rare5=rare5,
        n12=int(np.sum(strict12_mask)),
        n5=int(np.sum(rare5_mask)),
        n_islands=int(n_islands),
        island_iou=island_iou,
        island_hit=island_hit,
        split=float(split_ent),
        merge=float(merge_ent),
        large_kept=large_kept,
        cut_f1=cut_f1,
        false_cut=false_cut,
        missed_cut=missed_cut,
    )


def _edge_stats(
    A: Optional[sparse.spmatrix], y_true: np.ndarray
) -> Tuple[float, float, float]:
    if A is None or A.nnz == 0:
        return np.nan, np.nan, np.nan
    coo = sparse.triu(A.tocsr(), k=1).tocoo()
    if len(coo.data) == 0:
        return np.nan, np.nan, np.nan
    same = (y_true[coo.row] == y_true[coo.col]).astype(np.int64)
    w = coo.data.astype(np.float64)
    ce = float(np.sum(w[same == 0]) / max(np.sum(w), 1e-12))
    if np.all(same == 0) or np.all(same == 1):
        return np.nan, np.nan, ce
    return float(roc_auc_score(same, w)), float(average_precision_score(same, w)), ce


def _cohort_from_name(dataset: str, donor: str) -> str:
    d_low = dataset.lower()
    if "hbrc1" in d_low:
        return "HBRC1"
    if "dlpfc" in d_low:
        return "DLPFC_cal" if donor == "Br5292" else "DLPFC_noncal"
    if "her2" in d_low:
        return "HER2st"
    if "starmap" in d_low:
        return "STARmap"
    if "mouse" in d_low and "brain" in d_low:
        return "MouseBrain"
    if "melanoma" in d_low:
        return "Melanoma"
    if "xenium" in d_low:
        return "XeniumROI"
    return dataset


def _extract_matrix(
    adata: ad.AnnData,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
    if "highly_variable" in adata.var.columns:
        sub = adata[:, np.asarray(adata.var["highly_variable"].values, dtype=bool)]
    else:
        sub = adata
    X = sub.X.toarray() if sparse.issparse(sub.X) else np.asarray(sub.X)
    X = np.asarray(X, dtype=np.float64)
    coords = (
        np.asarray(adata.obsm["spatial"], dtype=np.float64)
        if "spatial" in adata.obsm
        else None
    )
    y_true = np.asarray(adata.obs["domain"].astype(str).values)
    return X, coords, y_true


def evaluate_embedding_all_heads(
    Z: np.ndarray,
    y_true: np.ndarray,
    adj: Optional[sparse.csr_matrix],
    sample: str,
    cohort: str,
    donor: str,
    seed: int,
    method: str,
    heads: Sequence[str],
) -> List[Dict[str, object]]:
    k_true = int(len(np.unique(y_true)))
    g = (
        _umap_fuzzy_igraph(Z, n_neighbors=15, seed=seed)
        if any("leiden" in h for h in heads)
        else None
    )
    rows: List[Dict[str, object]] = []
    for proto in heads:
        if proto == "auto_leiden":
            pred, res, sil = _leiden_auto(Z, g, seed=seed)
            raw_k, post = int(len(np.unique(pred))), "none"
        elif proto == "exact_leiden":
            pred, raw_k, res, post = _leiden_exact_k(Z, g, target_k=k_true, seed=seed)
            sil = np.nan
        elif proto == "gmm_oracle_k":
            gmm = GaussianMixture(
                n_components=min(k_true, len(Z)),
                covariance_type="diag",
                n_init=5,
                reg_covar=1e-5,
                random_state=int(seed),
            )
            pred = gmm.fit_predict(Z).astype(np.int64)
            raw_k, res, sil, post = int(len(np.unique(pred))), np.nan, np.nan, "none"
        elif proto == "kmeans_oracle_k":
            km = KMeans(
                n_clusters=min(k_true, len(Z)), n_init=15, random_state=int(seed)
            )
            pred = km.fit_predict(Z).astype(np.int64)
            raw_k, res, sil, post = int(len(np.unique(pred))), np.nan, np.nan, "none"
        else:
            raise ValueError(f"Unknown protocol: {proto}")

        met = _partition_metrics(y_true, pred, adj)
        row = dict(
            sample=sample,
            cohort=cohort,
            donor=donor,
            seed=int(seed),
            method=method,
            graph="G5_umap_fuzzy",
            protocol=proto,
            n_clusters=met["k"],
            raw_k=raw_k,
            res=res,
            sil=sil,
            post=post,
        )
        row.update(met)
        rows.append(row)
    return rows


def main() -> None:
    ver = _require_official_py_realm()
    parser = argparse.ArgumentParser(
        description="Run unified G5 benchmark with official py-realm."
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 19, 29, 41, 53])
    parser.add_argument("--d", type=int, default=20)
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run fast smoke suite (REALM, Init_dual, Initial, PCA; auto & exact Leiden).",
    )
    args = parser.parse_args()

    proc_dir = args.data_root / "processed"
    h5ads = sorted(proc_dir.rglob("*.h5ad"))
    if not h5ads:
        raise FileNotFoundError(f"No preprocessed .h5ad files found under {proc_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    heads = (
        ["auto_leiden", "exact_leiden"]
        if args.smoke
        else ["auto_leiden", "exact_leiden", "gmm_oracle_k", "kmeans_oracle_k"]
    )

    score_rows: List[Dict[str, object]] = []
    edge_rows: List[Dict[str, object]] = []

    print(
        f"Using official py-realm v{ver} on {len(h5ads)} section(s), seeds={args.seeds}, heads={heads}"
    )
    for h5_path in h5ads:
        adata = ad.read_h5ad(h5_path)
        sample = h5_path.stem
        dataset = (
            str(adata.obs["dataset"].iloc[0])
            if "dataset" in adata.obs.columns
            else sample
        )
        donor = (
            str(adata.obs["donor_id"].iloc[0])
            if "donor_id" in adata.obs.columns
            else sample
        )
        cohort = _cohort_from_name(dataset, donor)
        X, coords, y_true = _extract_matrix(adata)
        adj = _spatial_adj(coords) if coords is not None else None
        k_true = int(len(np.unique(y_true)))

        for seed in args.seeds:
            # 1. Official py-realm v0.5.0 (adaptive default)
            t0 = time.perf_counter()
            res_full = realm_pkg.realm(
                X,
                coords=coords,
                d=min(args.d, X.shape[0] - 1, X.shape[1]),
                seed=int(seed),
                cores=int(args.cores),
                check_connectivity=True,
                return_graphs=True,
            )
            w_full = time.perf_counter() - t0
            auroc_e, auprc_e, ce = _edge_stats(res_full.expression_affinity, y_true)
            auroc_s, auprc_s, cs = _edge_stats(res_full.spatial_affinity, y_true)
            edge_rows.append(
                dict(
                    sample=sample,
                    cohort=cohort,
                    donor=donor,
                    seed=int(seed),
                    method="REALM",
                    n=int(X.shape[0]),
                    k_true=k_true,
                    a_cv=float(getattr(res_full, "a_cv", np.nan)),
                    r2_self=float(getattr(res_full, "r2_self", np.nan)),
                    omega_eff=float(res_full.omega_eff),
                    lam_eff=float(res_full.lam_eff),
                    auroc_e=auroc_e,
                    auprc_e=auprc_e,
                    ce=ce,
                    auroc_s=auroc_s,
                    auprc_s=auprc_s,
                    cs=cs,
                    mono=int(bool(res_full.energy_monotone)),
                    cg_ok=int(bool(res_full.cg_converged)),
                    max_cg_res=float(res_full.max_cg_rel_residual),
                    n_comp_ok=int(
                        res_full.n_components_final == res_full.n_components_init
                    ),
                    n_edge_rej=0,
                    n_step_rej=0,
                    p_changed=np.nan,
                    wall=w_full,
                )
            )
            score_rows.extend(
                evaluate_embedding_all_heads(
                    res_full.embedding,
                    y_true,
                    adj,
                    sample,
                    cohort,
                    donor,
                    seed,
                    "REALM",
                    heads,
                )
            )

            # 2. Initial (t=0, no dual readout) and Init_dual (t=0, same dual readout) using matched calibrated (omega_eff, lam_eff)
            for tag, dual_mode in [("Initial", "none"), ("Init_dual", "zm_z")]:
                t0 = time.perf_counter()
                res_init = realm_pkg.realm(
                    X,
                    coords=coords,
                    d=min(args.d, X.shape[0] - 1, X.shape[1]),
                    omega=float(res_full.omega_eff),
                    lam=float(res_full.lam_eff),
                    max_iters=1,
                    dual_readout=dual_mode,
                    seed=int(seed),
                    cores=int(args.cores),
                    check_connectivity=True,
                    return_graphs=True,
                )
                w_init = time.perf_counter() - t0
                ae, ape, c_e = _edge_stats(res_init.expression_affinity, y_true)
                as_, aps, c_s = _edge_stats(res_init.spatial_affinity, y_true)
                edge_rows.append(
                    dict(
                        sample=sample,
                        cohort=cohort,
                        donor=donor,
                        seed=int(seed),
                        method=tag,
                        n=int(X.shape[0]),
                        k_true=k_true,
                        a_cv=float(getattr(res_full, "a_cv", np.nan)),
                        r2_self=float(getattr(res_full, "r2_self", np.nan)),
                        omega_eff=float(res_init.omega_eff),
                        lam_eff=float(res_init.lam_eff),
                        auroc_e=ae,
                        auprc_e=ape,
                        ce=c_e,
                        auroc_s=as_,
                        auprc_s=aps,
                        cs=c_s,
                        mono=int(bool(res_init.energy_monotone)),
                        cg_ok=int(bool(res_init.cg_converged)),
                        max_cg_res=float(res_init.max_cg_rel_residual),
                        n_comp_ok=int(
                            res_init.n_components_final == res_init.n_components_init
                        ),
                        n_edge_rej=0,
                        n_step_rej=0,
                        p_changed=np.nan,
                        wall=w_init,
                    )
                )
                score_rows.extend(
                    evaluate_embedding_all_heads(
                        res_init.embedding,
                        y_true,
                        adj,
                        sample,
                        cohort,
                        donor,
                        seed,
                        tag,
                        heads,
                    )
                )

            # 3. Expression-only PCA baseline
            d_eff = min(args.d, X.shape[0] - 1, X.shape[1])
            Z_pca = PCA(n_components=d_eff, random_state=int(seed)).fit_transform(X)
            score_rows.extend(
                evaluate_embedding_all_heads(
                    Z_pca, y_true, adj, sample, cohort, donor, seed, "PCA", heads
                )
            )

    scores_df = pd.DataFrame(score_rows)
    edges_df = pd.DataFrame(edge_rows)
    scores_df.to_csv(args.out_dir / "part1_core_g5_scores.tsv", sep="\t", index=False)
    edges_df.to_csv(args.out_dir / "part1_core_edges.tsv", sep="\t", index=False)
    print(
        f"Wrote {len(scores_df)} score rows and {len(edges_df)} edge rows to {args.out_dir}"
    )


if __name__ == "__main__":
    main()
