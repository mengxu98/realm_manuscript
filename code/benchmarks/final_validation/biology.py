from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from benchmark import inputs, root, save, ad, matrix, heads, cluster_embedding, seeds
from experimental import run_realm_cpp
from extension import heldout

panels = {
    "brain": "RELN MOBP PCP4 CUX2 RORB LAMP5 BCL11B TLE4 SNAP25 MBP".split(),
    "breast": "EPCAM KRT8 KRT18 COL1A1 CD3D PTPRC COL3A1 PECAM1".split(),
}


def main(job):
    path, donor, _ = job
    kind = "brain" if donor.startswith("Br") else "breast"
    dest = root / "biology" / (path.stem + ".tsv")
    if dest.exists():
        return pd.read_table(dest)
    a = ad.read_h5ad(path)
    xy = np.asarray(a.obsm["spatial"], float)
    hold = np.array(a.var_names.isin(panels[kind]))
    counts = sparse.csr_matrix(a.layers["raw_counts"], dtype=float)
    denom = np.maximum(1.0, counts[:, ~hold].sum(1).A1)
    X = (sparse.diags(1e4 / denom) @ counts[:, ~hold]).tocsr()
    X.data = np.log1p(X.data)
    var = X.multiply(X).mean(0).A1 - X.mean(0).A1 ** 2
    x = matrix(X[:, np.argsort(-var, kind="stable")[:2000]])
    h = np.log1p(matrix(counts[:, hold]) * (1e4 / denom[:, None]))
    names = np.array(a.var_names[hold])
    assert (
        np.isfinite(x).all()
        and hold.sum() > 0
        and set(names).isdisjoint(a.var_names[~hold])
    )
    tile = (
        np.floor((xy - xy.min(0)) / np.maximum(np.ptp(xy, axis=0), 1e-9) * 3)
        .astype(int)
        .clip(0, 2)
    )
    groups = np.unique(tile, axis=0, return_inverse=True)[1]
    ix = [np.flatnonzero(groups == i) for i in np.unique(groups)]
    rows = []
    for seed in seeds:
        r = run_realm_cpp(x, xy, seed=seed, n_jobs=2, audit=True)
        assert r["cg_converged"] and r["energy_monotone"]
        for method, z in [("Initial", r["inspection"]["Z0"]), ("REALM", r["Z"])]:
            p, _ = cluster_embedding(z, mode=heads[0], seed=seed)
            k = len(np.unique(p))
            score = heldout(xy, h, p)
            spatial = KMeans(k, n_init=10, random_state=seed).fit_predict(xy)
            rng = np.random.default_rng(seed)
            null = []
            for _ in range(49):
                q = p.copy()
                for u in ix:
                    q[u] = rng.permutation(p[u])
                null.append(heldout(xy, h, q))
            rows.append(
                dict(
                    sample=path.stem,
                    donor=donor,
                    kind=kind,
                    seed=seed,
                    method=method,
                    k=k,
                    n_genes=len(names),
                    genes=",".join(names),
                    r2=score,
                    coord=heldout(xy, h, spatial),
                    null=np.mean(null),
                    null95=np.quantile(null, 0.95),
                )
            )
    df = pd.DataFrame(rows)
    save(df, dest)
    print(path.stem, len(names), flush=True)
    return df


if __name__ == "__main__":
    (root / "biology").mkdir(exist_ok=True)
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        df = pd.concat(list(pool.map(main, inputs())), ignore_index=True)
    assert len(df) == 210
    save(df, root / "out/biology.tsv")
