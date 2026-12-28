from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from capture import ad, inputs, root, seeds
from score import graph_edges, components, metrics, cluster_embedding
from pilot import generate, observed


def residual(X, xy):
    design = np.column_stack([np.ones(len(xy)), xy - xy.mean(0)])
    r = X - design @ np.linalg.lstsq(design, X, rcond=None)[0]
    r /= np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-10)
    return r


def coherence(r, xy, rng):
    gram = (r @ r.T).astype(np.float32)
    idx = cKDTree(xy).query(xy, k=16)[1]
    i, j = np.triu_indices(idx.shape[1], 1)

    def score(nn):
        return gram[nn[:, i], nn[:, j]].mean(1)

    actual = score(idx)
    null = np.array([score(rng.permutation(len(xy))[idx]) for _ in range(19)])
    return actual, null


def scan(X, xy, p, edges, seed):
    rng = np.random.default_rng(seed + 6107)
    actual, null = coherence(residual(X, xy), xy, rng)
    present = actual.mean() > null.mean(1).max() or actual.max() > null.max()
    base = p.copy() if present else np.zeros_like(p)
    result = base.copy()
    for k in np.unique(base):
        idx = np.flatnonzero(base == k)
        if len(idx) < max(80, 0.15 * len(p)):
            continue
        a, u = coherence(residual(X[idx], xy[idx]), xy[idx], rng)
        active = np.zeros(len(p), bool)
        active[idx] = a > np.quantile(u, 0.99)
        core = np.zeros(len(p), bool)
        core[idx] = a > u.max()
        cc = components(active.astype(int), edges)
        for label in np.unique(cc[active & core]):
            mask = cc == label
            if 5 <= mask.sum() <= min(0.10 * len(p), 0.30 * len(idx)):
                result[mask] = result.max() + 1
    return base, result, int(present), float(actual.mean()), float(null.mean(1).max())


def run(job):
    name, seed = job
    file = root / "local_trial" / f"{name}_{seed}.tsv"
    if file.exists():
        return
    if name.startswith("S"):
        X, xy, y, fine = generate(int(name[1:]), seed)
        donor = name
        z = observed.run_realm_cpp(
            X, xy, seed=seed, n_jobs=4, return_edge_history=True
        )["Z_history"]
    else:
        path, donor, _ = next(z for z in inputs() if z[0].stem == name)
        data = ad.read_h5ad(path)
        X = data.X[:, data.var.highly_variable.values]
        X = np.asarray(X.toarray() if sparse.issparse(X) else X, dtype=float)
        xy = np.asarray(data.obsm["spatial"], float)
        y = np.unique(data.obs.domain.astype(str).values, return_inverse=True)[1]
        fine = None
        with np.load(root / "confirm/cache" / f"{name}_{seed}.npz") as f:
            z = f["z"]
            np.testing.assert_array_equal(f["y"], y)
            np.testing.assert_array_equal(f["coords"], xy)
    edges = graph_edges(xy)
    rows = []
    for it in [2, 4, 7]:
        p, _ = cluster_embedding(z[it], mode="leiden_estimated_k", seed=seed)
        b, q, present, signal, noise = scan(X, xy, p, edges, seed)
        for tag, pred in [("original", p), ("null_check", b), ("local", q)]:
            for label, truth in [("main", y), ("fine", fine)]:
                if truth is None:
                    continue
                result = metrics(truth, pred, edges, components(truth, edges))
                rows.append(
                    dict(
                        sample=name,
                        donor=donor,
                        seed=seed,
                        iteration=it,
                        policy=tag,
                        target=label,
                        present=present,
                        signal=signal,
                        noise=noise,
                        **result,
                    )
                )
    tmp = file.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, sep="\t", index=False)
    tmp.replace(file)
    print(name, seed, flush=True)


if __name__ == "__main__":
    (root / "local_trial").mkdir(exist_ok=True)
    jobs = [(f"S{i}", s) for i in range(1, 7) for s in (11, 19, 29)]
    jobs += [
        (p.stem, s) for p, d, h in inputs() if d in ("Br5292", "HBRC1") for s in seeds
    ]
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, jobs))
    df = pd.concat(
        [
            pd.read_table(root / "local_trial" / f"{name}_{seed}.tsv")
            for name, seed in jobs
        ]
    )
    assert len(df) == 414
    df.to_csv(root / "readouts/local.tsv", sep="\t", index=False)
    df.groupby(["donor", "target", "iteration", "policy"]).mean(
        numeric_only=True
    ).to_csv(root / "readouts/local_means.tsv", sep="\t")
