from multiprocessing import get_context
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os
import sys
import numpy as np
import pandas as pd
import h5py
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment
from scipy.special import entr
from sklearn.metrics import adjusted_rand_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from benchmark import (
    ad,
    root,
    save,
    matrix,
    fit,
    heads,
    cluster_embedding,
    graph_edges,
    components,
    metrics,
    cellcharter,
    delaunay,
)
from experimental import run_realm_cpp, _load_realm_cpp_lib

data = Path(
    os.environ.get("REALM_DATA_ROOT", str(Path(__file__).resolve().parents[3] / "data"))
)
ext = root / "external"


def prepare_cells():
    for name, label in [
        ("merfish", "Cell_class"),
        ("seqfish", "celltype_mapped_refined"),
    ]:
        src = data / "raw/unseen_external" / (name + ".h5ad")
        a = ad.read_h5ad(src)
        xy = np.asarray(a.obsm["spatial"], float)
        b = (
            np.unique(a.obs.Bregma, return_inverse=True)[1]
            if name == "merfish"
            else np.zeros(len(xy), int)
        )
        for j in np.unique(b):
            mask = b == j
            x = np.log1p(matrix(a.X[mask]))
            y = (
                a.obs[label]
                .iloc[np.flatnonzero(mask)]
                .fillna(np.nan)
                .astype(str)
                .values.astype(str)
            )
            export(f"{name}_{j:02d}", x, xy[mask], y)
    for rep in (1, 2):
        a = ad.read_h5ad(
            data / f"processed/tier3_ext_xenium_breast/xenium_rep{rep}_ws.h5ad"
        )
        xy = np.asarray(a.obsm["spatial"], float)
        hv = np.asarray(a.var.highly_variable, bool)
        keep = np.asarray(a.var.stavag_heldout, bool)
        assert not np.any(keep & hv)
        for j, (u, v) in enumerate(
            ((0.25, 0.25), (0.25, 0.75), (0.75, 0.25), (0.75, 0.75))
        ):
            c = xy.min(0) + np.ptp(xy, axis=0) * np.array([u, v])
            idx = cKDTree(xy).query(c, k=3000)[1]
            y = a.obs.domain.iloc[idx].astype(str).values.astype(str)
            export(
                f"xenium_{rep}_{j}",
                matrix(a.X[idx][:, hv]),
                xy[idx],
                y,
                matrix(a.X[idx][:, keep]),
            )


def prepare_crc():
    with h5py.File(root / "crc/matrix.h5", "r") as f:
        m = f["matrix"]
        bar = m["barcodes"][:].astype(str)
        X = sparse.csr_matrix(
            (m["data"][:].astype(float), m["indices"][:], m["indptr"][:]),
            shape=tuple(m["shape"][:][::-1]),
        )
        X = X[:, m["features/feature_type"][:].astype(str) == "Gene Expression"]
    xy = np.array(
        [[int(b.split("_")[2]), int(b.split("_")[3].split("-")[0])] for b in bar]
    )
    X = (sparse.diags(1e4 / np.maximum(1, X.sum(1).A1)) @ X).tocsr()
    X.data = np.log1p(X.data)
    var = X.multiply(X).mean(0).A1 - X.mean(0).A1 ** 2
    X = X[:, np.argsort(-var, kind="stable")[:2000]]
    y = (
        pd.read_csv(root / "crc/annotation.csv", sep="\t", header=None, index_col=0)[1]
        .reindex(bar)
        .astype(str)
        .values.astype(str)
    )
    print(len(y), pd.Series(y).value_counts(), flush=True)
    for i, j in np.unique(xy // 72, axis=0):
        b = ((xy // 72) == [i, j]).all(1)
        if b.sum() >= 500:
            export(f"crc_{i}_{j}", matrix(X[b]), xy[b].astype(float), y[b])


def export(name, x, xy, y, h=np.empty((0, 0))):
    assert len(x) == len(y) == len(xy)
    np.savez(ext / (name + ".npz"), x=x, xy=xy, y=y, hold=h)


def heldout(xy, h, p):
    a = np.clip(
        ((xy - xy.min(0)) / np.maximum(np.ptp(xy, axis=0), 1e-9) * 4).astype(int), 0, 3
    )
    folds = (a[:, 0] + 2 * a[:, 1]) % 4

    def score(g):
        num = den = 0.0
        for k in range(4):
            test = folds == k
            train = ~test
            mu = h[train].mean(0)
            pred = np.repeat(mu[None, :], test.sum(), axis=0)
            for t in np.unique(g[test]):
                b = train & (g == t)
                if b.any():
                    pred[g[test] == t] = h[b].mean(0)
            num += np.sum((h[test] - pred) ** 2)
            den += np.sum((h[test] - mu) ** 2)
        return 1 - num / den

    return score(p)


def classes(y, p):
    p = np.unique(p, return_inverse=True)[1]
    t = np.bincount(
        y * (p.max() + 1) + p, minlength=(y.max() + 1) * (p.max() + 1)
    ).reshape(-1, p.max() + 1)
    a, b = linear_sum_assignment(-t.T)
    f = np.zeros(len(t))
    f[b] = 2 * t[b, a] / (t.sum(1)[b] + t.sum(0)[a])
    h = entr(t / t.sum()).sum()
    return dict(
        k=t.shape[1],
        k_true=t.shape[0],
        macro=f.mean(),
        ari=adjusted_rand_score(y, p),
        split=h - entr(t.sum(1) / t.sum()).sum(),
        merge=h - entr(t.sum(0) / t.sum()).sum(),
    )


def run(path):
    d = ext / path.stem
    d.mkdir(exist_ok=True)
    file = d / "scores.tsv"
    if file.exists():
        return pd.read_table(file)
    z = np.load(path)
    x, xy, label, h = z["x"], z["xy"], z["y"], z["hold"]
    crc = path.stem.startswith("crc")
    ok = ~np.isin(
        np.char.lower(label),
        ["nan", "none", "na", "unannotated", "unknown", "unassigned", "outside", ""],
    )
    y = np.unique(label[ok], return_inverse=True)[1]
    if crc and ok.sum() > 1:
        edges = graph_edges(xy[ok])
        comp = components(y, edges)
    ss = (11, 19, 29) if crc else (11,)
    if len(x) > 8000:
        pc = PCA(n_components=20, random_state=11).fit_transform(x)
        it = [
            (
                11,
                dict(
                    PCA=pc,
                    CellCharter_agg=StandardScaler().fit_transform(
                        cellcharter()(delaunay(xy), pc, [0, 1, 2, 3], ["mean"])
                    ),
                ),
            )
        ]
    else:
        it = fit(x, xy, d, "ST" if crc else "Visium", ss)
    rows = []
    for seed, emb in it:
        res = run_realm_cpp(x, xy, n_jobs=4, seed=seed, audit=True)
        assert (
            res["energy_monotone"]
            and res["cg_converged"]
            and res["n_components_init"] == res["n_components_final"]
        )
        emb.update(Initial=res["inspection"]["Z0"], REALM=res["Z"])
        preds = {}
        for method, q in emb.items():
            for head in heads[:2] if crc and len(np.unique(y)) >= 2 else heads[:1]:
                p, meta = cluster_embedding(
                    q,
                    mode=head,
                    n_clusters=None if head == heads[0] else len(np.unique(y)),
                    seed=seed,
                )
                preds[method + "_" + head] = p
                if crc and ok.sum() > 1:
                    m = metrics(y, p[ok], edges, comp)
                elif ok.any():
                    m = classes(y, p[ok])
                else:
                    m = {}
                if len(h):
                    m["heldout"] = heldout(xy, h, p)
                rows.append(
                    dict(
                        sample=path.stem,
                        n=len(p),
                        annotated=ok.sum(),
                        seed=seed,
                        head=head,
                        method=method,
                        **m,
                    )
                )
        np.savez_compressed(d / f"pred_{seed}.npz", **preds)
    df = pd.DataFrame(rows)
    save(df, file)
    print(path.stem, len(df), flush=True)
    return df


if __name__ == "__main__":
    ext.mkdir(exist_ok=True)
    kind = sys.argv[1]
    if kind == "cells":
        prepare_cells()
    elif kind == "crc":
        prepare_crc()
    paths = sorted(
        p for p in ext.glob("*.npz") if p.stem.startswith("crc") == (kind == "crc")
    )
    assert paths
    _load_realm_cpp_lib()
    with ProcessPoolExecutor(
        8 if kind == "crc" else 4, mp_context=get_context("spawn")
    ) as pool:
        df = pd.concat(list(pool.map(run, paths)), ignore_index=True)
    save(df, root / f"out/{kind}.tsv")
