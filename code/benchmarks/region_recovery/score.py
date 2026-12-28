import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import pandas as pd
import leidenalg
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.special import entr
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, silhouette_score
from eval.clustering_heads import _build_igraph_from_embedding, cluster_embedding

root = Path(__file__).resolve().parent
grid = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.60, 0.80, 1.0, 1.20, 1.50, 2.0)
legacy = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2)


def graph_edges(coords):
    kd = cKDTree(coords)
    step = np.median(kd.query(coords, k=2)[0][:, 1])
    if step <= 0:
        raise ValueError("Invalid spatial spacing")
    return kd.query_pairs(1.35 * step, output_type="ndarray").T


def components(y, edges):
    i, j = edges
    k = y[i] == y[j]
    A = sparse.coo_matrix((np.ones(k.sum()), (i[k], j[k])), shape=(len(y), len(y)))
    return sparse.csgraph.connected_components(A, directed=False)[1]


def table(y, p):
    m = int(p.max()) + 1
    return np.bincount(
        y.astype(np.int64) * m + p, minlength=(int(y.max()) + 1) * m
    ).reshape(-1, m)


def mean(x):
    return float(np.mean(x)) if len(x) else np.nan


def metrics(y, p, edges, comp):
    _, p = np.unique(p, return_inverse=True)
    t = table(y, p)
    sizes = t.sum(1)
    n = len(y)
    a, b = linear_sum_assignment(-t.T)
    f = np.zeros(len(sizes))
    f[b] = 2 * t[b, a] / (sizes[b] + t.sum(0)[a])
    small = sizes <= 0.12 * n
    thin = f[small] if small.any() else f[np.argsort(sizes, kind="stable")[:2]]
    h = entr(t / n).sum()
    split = h - entr(sizes / n).sum()
    merge = h - entr(t.sum(0) / n).sum()
    large = sizes >= 0.25 * n
    u = table(comp, components(p, edges))
    counts = u.sum(1)
    keep = (counts >= 5) & (counts <= 0.05 * n)
    iou = (u[keep] / (counts[keep, None] + u.sum(0)[None, :] - u[keep])).max(axis=1)
    i, j = edges
    cut_y, cut_p = y[i] != y[j], p[i] != p[j]
    denom = cut_y.sum() + cut_p.sum()
    return dict(
        k=t.shape[1],
        k_true=len(sizes),
        k_error=abs(len(sizes) - t.shape[1]),
        macro=f.mean(),
        ari=adjusted_rand_score(y, p),
        legacy12=thin.mean(),
        strict12=mean(f[small]),
        rare5=mean(f[sizes <= 0.05 * n]),
        n12=int(small.sum()),
        n5=int((sizes <= 0.05 * n).sum()),
        n_islands=int(keep.sum()),
        island_iou=mean(iou),
        island_hit=mean(iou >= 0.5),
        split=split,
        merge=merge,
        large_kept=mean(t.max(1)[large] / sizes[large]),
        cut_f1=2 * (cut_y & cut_p).sum() / denom if denom else 1.0,
        false_cut=mean(cut_p[~cut_y]),
        missed_cut=mean(~cut_p[cut_y]),
    )


def partitions(z, seed, resolutions):
    graph = _build_igraph_from_embedding(z)
    sub = (
        np.random.default_rng(seed).choice(len(z), 2000, replace=False)
        if len(z) > 2000
        else np.arange(len(z))
    )
    for r in resolutions:
        pred = np.array(
            leidenalg.find_partition(
                graph,
                leidenalg.RBConfigurationVertexPartition,
                weights="weight",
                resolution_parameter=r,
                seed=seed,
            ).membership
        )
        k = len(np.unique(pred[sub]))
        sil = (
            silhouette_score(z[sub], pred[sub], metric="cosine")
            if 1 < k < len(sub)
            else -1.5
        )
        yield r, pred, sil


def score_file(path):
    dest = root / "scores" / (path.stem + ".tsv")
    if dest.exists():
        return path.stem
    with np.load(path) as f:
        arr, y, seed, coords, donor, name = (
            f["z"],
            f["y"],
            int(f["seed"]),
            f["coords"],
            str(f["donor"]),
            str(f["sample"]),
        )
        stats, tr = f["stats"], json.loads(str(f["trajectory"]))
    edges = graph_edges(coords)
    comp = components(y, edges)
    rows = []
    for it, z in enumerate(arr):
        endpoint = it in (0, len(arr) - 1)
        base = dict(
            sample=name,
            donor=donor,
            seed=seed,
            iteration=it,
            final=it == len(arr) - 1,
            energy=tr[it]["energy"],
            eff_e=stats[it, 0, 0],
            eff_s=stats[it, 1, 0],
            cross_e=stats[it, 0, 2],
            cross_s=stats[it, 1, 2],
        )
        for r, p, s in partitions(z, seed, grid if endpoint else legacy):
            rows.append(dict(**base, resolution=r, sil=s, **metrics(y, p, edges, comp)))
        if endpoint:
            p, meta = cluster_embedding(
                z, mode="leiden_exact_k", n_clusters=len(np.unique(y)), seed=seed
            )
            rows.append(
                dict(**base, resolution=-1.0, sil=np.nan, **metrics(y, p, edges, comp))
            )
    tmp = dest.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False, sep="\t")
    tmp.replace(dest)
    return path.stem


def test():
    y = np.repeat([0, 1], 10)
    p = np.repeat(np.arange(4), 5)
    e = graph_edges(np.column_stack([np.arange(20), np.zeros(20)]))
    m = metrics(y, y, e, components(y, e))
    assert (
        m["macro"] == 1
        and m["cut_f1"] == 1
        and m["split"] == 0
        and np.isnan(m["strict12"])
    )
    s = metrics(y, p, e, components(y, e))
    u = metrics(p, y, e, components(p, e))
    assert np.isclose(s["split"], np.log(2)) and np.isclose(s["merge"], 0)
    assert np.isclose(u["merge"], np.log(2)) and np.isclose(u["split"], 0)
    x = np.repeat([0, 1, 0], [60, 5, 60])
    e = graph_edges(np.column_stack([np.arange(125), np.zeros(125)]))
    assert metrics(x, 1 - x, e, components(x, e))["island_iou"] == 1
    assert metrics(x, np.zeros_like(x), e, components(x, e))["island_hit"] == 0


if __name__ == "__main__":
    test()
    paths = sorted((root / "cache").glob("*.npz"))
    assert len(paths) == 105
    (root / "scores").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=10) as pool:
        for item in pool.map(score_file, paths):
            print(item, flush=True)
