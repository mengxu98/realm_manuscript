from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace
from sklearn.cluster import KMeans
import numpy as np
import pandas as pd
from benchmark import (
    save,
    graph_edges,
    seeds,
    cluster_embedding,
    banksy,
    Run_GPCA,
    ad,
    PCA,
)
from experimental import run_realm_cpp
from extension import heldout
from contextual import contextual


def run(row):
    stem = row.sample
    d = Path("external") / stem
    dest = d / "scores.tsv"
    if dest.exists():
        return pd.read_table(dest)
    file = Path("scc") / (stem + ".npz")
    with np.load(file) as f:
        x, xy, h, img = [f[k] for k in ["x", "xy", "marker", "image"]]
    assert len(x) == row.kept and x.shape[1] == 2000 and img.shape == (len(x), 6)
    if not (d / "finished").exists():
        banksy(d, x, xy)
        (d / "finished").write_text("ok\n")
    gp, _ = Run_GPCA(
        ad.AnnData(x - x.mean(0)),
        location=xy,
        platform="ST",
        n_components=20,
        mode="exact",
        _lambda=0.5,
    )
    i, j = graph_edges(xy)
    rows = []
    predictions = {}
    for seed in seeds:
        fit = run_realm_cpp(x, xy, seed=seed, n_jobs=2, audit=True)
        assert (
            fit["energy_monotone"]
            and fit["cg_converged"]
            and fit["n_components_init"] == fit["n_components_final"]
        )
        z = fit["Z"]
        embs = dict(
            REALM=z,
            Initial=fit["inspection"]["Z0"],
            **contextual(z, xy),
            PCA=PCA(n_components=20, random_state=seed).fit_transform(x),
            GraphPCA=np.asarray(gp),
        )
        for v in ("0.2", "0.8"):
            embs["BANKSY_" + v] = np.fromfile(d / f"bank{v}_{seed}.bin").reshape(
                len(x), 20
            )

        def km(a, k):
            p = KMeans(n_clusters=k, n_init=15, random_state=seed).fit_predict(a)
            assert len(np.unique(p)) == k
            return p

        ctrl = {}
        target = None
        for name, a in embs.items():
            assert len(a) == len(x) and np.isfinite(a).all()
            p, meta = cluster_embedding(a, mode="leiden_estimated_k", seed=seed)
            k = len(np.unique(p))
            if target is None:
                target = k
            for head, g in [("auto", p), ("common", km(a, target))]:
                count = len(np.unique(g))
                if count not in ctrl:
                    ctrl[count] = km(xy, count)
                co = ctrl[count]
                predictions[f"{seed}_{name}_{head}"] = g
                rows.append(
                    dict(
                        sample=stem,
                        donor=row.donor,
                        seed=seed,
                        method=name,
                        head=head,
                        k=count,
                        spots=len(g),
                        cut=(g[i] != g[j]).mean(),
                        marker=heldout(xy, h, g),
                        image=heldout(xy, img, g),
                        coord_marker=heldout(xy, h, co),
                        coord_image=heldout(xy, img, co),
                    )
                )
    df = pd.DataFrame(rows)
    assert len(df) == 90 and np.isfinite(df.select_dtypes("number").values).all()
    np.savez_compressed(d / "partitions.npz", **predictions)
    save(df, dest)
    print(stem, len(df), flush=True)
    return df


if __name__ == "__main__":
    jobs = [
        SimpleNamespace(**row)
        for row in pd.read_table("prepare.tsv").to_dict("records")
    ]
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        df = pd.concat(pool.map(run, jobs), ignore_index=True)
    assert len(df) == 1080
    save(df, Path("external.tsv"))
