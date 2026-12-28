from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy import sparse
from capture import ad, inputs, root, seeds
from score import graph_edges, components, metrics, cluster_embedding
from pilot import generate, observed


def evidence(p, edges, distances):
    i, j = edges
    same = p[i] == p[j]
    deg = np.bincount(edges[:, same].ravel(), minlength=len(p))
    sums = np.bincount(
        edges[:, same].ravel(), weights=np.tile(distances[same], 2), minlength=len(p)
    )
    within = sums / np.maximum(1, deg)
    use = (~same) & (deg[i] > 0) & (deg[j] > 0)
    a, b = np.minimum(p[i], p[j]), np.maximum(p[i], p[j])
    pairs = a * (1 + p.max()) + b
    for code in np.unique(pairs[use]):
        idx = np.flatnonzero((pairs == code) & use)
        if len(idx) < 5:
            continue
        gap = distances[idx] - 0.5 * (within[i[idx]] + within[j[idx]])
        yield (
            gap.mean() / (gap.std(ddof=1) / np.sqrt(len(idx)) + 1e-12),
            int(a[idx[0]]),
            int(b[idx[0]]),
        )


def merge(p, edges, D, threshold):
    p = p.copy()
    while True:
        score, a, b = min(evidence(p, edges, D), default=(np.inf, 0, 0))
        if score >= threshold:
            return np.unique(p, return_inverse=True)[1]
        p[p == b] = a


def run(job):
    name, seed = job
    file = root / "boundary_trial" / f"{name}_{seed}.tsv"
    if file.exists():
        return
    if name.startswith("S"):
        X, xy, y, fine = generate(int(name[1:]), seed)
        donor = name
    else:
        path, donor, _ = next(z for z in inputs() if z[0].stem == name)
        data = ad.read_h5ad(path)
        X = data.X[:, data.var.highly_variable.values]
        X = np.asarray(X.toarray() if sparse.issparse(X) else X, dtype=float)
        xy = np.asarray(data.obsm["spatial"], float)
        y = np.unique(data.obs.domain.astype(str).values, return_inverse=True)[1]
        fine = None
    ix = np.random.default_rng(seed + 1129).permutation(X.shape[1])
    val, train = np.split(ix, [len(ix) // 4])
    res = observed.run_realm_cpp(
        X[:, train], xy, seed=seed, n_jobs=4, return_edge_history=True
    )
    assert res["energy_monotone"] and res["cg_converged"]
    edges = graph_edges(xy)
    V = X[:, val]
    V = V - V.mean(0)
    V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-10)
    D = 1 - np.einsum("ij,ij->i", V[edges[0]], V[edges[1]])
    rows = []
    for variant, z in [("static", res["Z_history"][0]), ("full", res["Z"])]:
        p, _ = cluster_embedding(z, mode="leiden_estimated_k", seed=seed)
        for policy, pred in [
            ("original", p),
            ("nonpositive", merge(p, edges, D, 0)),
            ("weak", merge(p, edges, D, 1)),
        ]:
            for label, truth in [("main", y), ("fine", fine)]:
                if truth is None:
                    continue
                result = metrics(truth, pred, edges, components(truth, edges))
                rows.append(
                    dict(
                        sample=name,
                        donor=donor,
                        seed=seed,
                        variant=variant,
                        policy=policy,
                        target=label,
                        **result,
                    )
                )
    tmp = file.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, sep="\t", index=False)
    tmp.replace(file)
    print(name, seed, flush=True)


if __name__ == "__main__":
    (root / "boundary_trial").mkdir(exist_ok=True)
    jobs = [(f"S{i}", s) for i in range(1, 7) for s in (11, 19, 29)]
    jobs += [
        (p.stem, s) for p, d, h in inputs() if d in ("Br5292", "HBRC1") for s in seeds
    ]
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, jobs))
    df = pd.concat(
        [
            pd.read_table(root / "boundary_trial" / f"{name}_{seed}.tsv")
            for name, seed in jobs
        ]
    )
    assert len(df) == 276
    df.to_csv(root / "readouts/boundary.tsv", sep="\t", index=False)
    df.groupby(["donor", "target", "variant", "policy"]).mean(numeric_only=True).to_csv(
        root / "readouts/boundary_means.tsv", sep="\t"
    )
