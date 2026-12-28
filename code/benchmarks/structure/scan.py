from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from multiprocessing import get_context
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score
from benchmark import inputs, load, save, original, root, seeds, Run_GPCA, ad, PCA
from score import grid, legacy, partitions, graph_edges, components, metrics
from experimental import run_realm_cpp
from optimize import options


def trajectory_score(zs, pred, seed):
    sub = (
        np.random.default_rng(seed).choice(len(pred), 2000, replace=False)
        if len(pred) > 2000
        else np.arange(len(pred))
    )
    labels = pred[sub]
    if not 1 < len(np.unique(labels)) < len(sub):
        return -1.5
    return np.mean([silhouette_score(z[sub], labels, metric="cosine") for z in zs])


def scan(job):
    p, donor, _ = job
    dest = Path("parts") / (p.stem + ".tsv")
    if dest.exists():
        return pd.read_table(dest)
    x, xy, y, _ = load(job)
    edges = graph_edges(xy)
    comp = components(y, edges)
    platform = "ST" if p.stem.startswith("her2st") else "Visium"
    gp, _ = Run_GPCA(
        ad.AnnData(x - x.mean(0)),
        location=xy,
        platform=platform,
        n_components=20,
        mode="exact",
        _lambda=0.5,
    )
    rows = []
    for seed in seeds:
        stem = f"{p.stem}_{seed}"
        with np.load(original / "confirm/cache" / (stem + ".npz")) as f:
            zs = f["z"]
            assert (
                len(zs) == 8
                and np.array_equal(y, f["y"])
                and np.allclose(xy, f["coords"])
            )
        old = pd.read_table(original / "confirm/scores" / (stem + ".tsv"))
        for t, name in [(0, "Initial"), (7, "REALM")]:
            data = old[(old.iteration == t) & (old.resolution > 0)].copy()
            assert len(data) == len(grid)
            data["path_sil"] = np.nan
            if t == 7:
                for r, pred, sil in partitions(zs[t], seed, legacy):
                    idx = data.resolution == r
                    assert idx.sum() == 1
                    np.testing.assert_allclose(data.loc[idx, "sil"], sil, atol=1e-8)
                    data.loc[idx, "path_sil"] = trajectory_score(zs, pred, seed)
            rows.extend(data.assign(method=name).to_dict("records"))
        embs = {
            "GraphPCA": np.asarray(gp),
            "PCA": PCA(n_components=20, random_state=seed).fit_transform(x),
        }
        for v in ("0.2", "0.8"):
            embs["BANKSY_" + v] = np.fromfile(
                root / "refs" / p.stem / f"bank{v}_{seed}.bin"
            ).reshape(len(x), 20)
        for tag in ("no_affine", "no_edges", "no_basis", "fixedrank", "uncoupled"):
            kw = {"update_edges": False} if tag == "no_edges" else options(tag, x, seed)
            out = run_realm_cpp(x, xy, seed=seed, n_jobs=2, **kw)
            assert (
                out["energy_monotone"]
                and out["cg_converged"]
                and out["n_components_init"] == out["n_components_final"]
            )
            embs[tag] = out["Z"]
        for name, z in embs.items():
            for r, pred, sil in partitions(z, seed, grid):
                rows.append(
                    dict(
                        sample=p.stem,
                        donor=donor,
                        seed=seed,
                        method=name,
                        resolution=r,
                        sil=sil,
                        **metrics(y, pred, edges, comp),
                    )
                )
        print(stem, flush=True)
    cols = "sample donor seed method resolution sil path_sil k k_true macro ari strict12 rare5 island_iou split merge large_kept false_cut missed_cut cut_f1".split()
    table = pd.DataFrame(rows)[cols]
    assert len(table) == 660
    save(table, dest)
    return table


if __name__ == "__main__":
    jobs = [j for j in inputs() if j[1] not in ("HBRC1", "Br5292")]
    assert len(jobs) == 16
    jobs.sort(key=lambda x: -x[0].stat().st_size)
    Path("parts").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=8, mp_context=get_context("spawn")) as pool:
        df = pd.concat(pool.map(scan, jobs), ignore_index=True)
    assert len(df) == 10560 and df.path_sil.count() == 480
    save(df, Path("scan.tsv"))
