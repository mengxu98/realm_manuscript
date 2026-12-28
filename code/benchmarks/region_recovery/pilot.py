from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import orthogonal_procrustes
from sklearn.utils.extmath import randomized_svd
from capture import inputs, ad, seeds, root
from score import graph_edges, components, metrics, cluster_embedding
import observed
import gated


def generate(scenario, seed):
    rng = np.random.default_rng(10000 * scenario + seed)
    xy = np.indices((50, 50)).reshape(2, -1).T.astype(float)
    x, y = xy.T
    truth = (x >= 30).astype(int)
    fine = None
    if scenario == 1:
        truth[(x - 14) ** 2 + (y - 25) ** 2 <= 16] = 2
    elif scenario == 2:
        truth[(x >= 16) & (x < 18)] = 2
    elif scenario == 3:
        truth[
            ((x - 8) ** 2 + (y - 10) ** 2 <= 9) | ((x - 19) ** 2 + (y - 36) ** 2 <= 9)
        ] = 2
    elif scenario in (4, 5):
        truth[:] = 0
    elif scenario == 6:
        fine = truth.copy()
        fine[(x - 14) ** 2 + (y - 25) ** 2 <= 16] = 2
    g = 500
    latent = rng.normal(0, 0.25, (len(x), 8)) @ rng.normal(0, 0.28, (8, g))
    mu = rng.normal(-1, 0.65, g) + latent
    mu[truth == 1, :65] += 1.05
    mu[truth == 2, 65:130] += 1.15
    if scenario == 4:
        mu[:, :65] += 1.5 * x[:, None] / 49
    if scenario == 5:
        mu[rng.choice(len(x), 100, replace=False), 65:130] += rng.normal(
            0, 0.85, (100, 65)
        )
    if fine is not None:
        mu[fine == 2, 65:130] += 0.75
    mu += rng.normal(0, 0.35, (len(x), 1))
    counts = rng.poisson(rng.gamma(3.0, np.exp(mu) / 3.0))
    X = np.log1p(counts * (1e4 / np.maximum(1, counts.sum(axis=1, keepdims=True))))
    return X, xy, truth, fine


def reliability(X, seed):
    views = []
    for idx in np.array_split(np.random.default_rng(seed).permutation(X.shape[1]), 2):
        v = X[:, idx]
        u, s, _ = randomized_svd(
            v - v.mean(0), n_components=15, n_iter=4, random_state=seed
        )
        views.append(u * s)

    def gate(ptr, j):
        i = np.repeat(np.arange(len(X)), np.diff(ptr))
        ratios = []
        for view in views:
            dist = np.linalg.norm(view[i] - view[j], axis=1)
            scale = np.add.reduceat(dist, ptr[:-1]) / np.diff(ptr)
            ratios.append(dist / np.maximum(0.5 * (scale[i] + scale[j]), 1e-10))
        return np.clip(np.minimum(*ratios) - 0.4, 0.15, 1.0)

    return gate


def evaluate(task):
    name, seed = task
    file = root / "trial" / f"{name}_{seed}.tsv"
    if file.exists():
        return
    if name.startswith("S"):
        X, xy, y, fine = generate(int(name[1:]), seed)
        donor = name
    else:
        p, donor, _ = next(x for x in inputs() if x[0].stem == name)
        a = ad.read_h5ad(p)
        X = a.X[:, a.var.highly_variable.values]
        X = np.asarray(X.toarray() if sparse.issparse(X) else X, dtype=float)
        xy = np.asarray(a.obsm["spatial"], float)
        y = np.unique(a.obs.domain.astype(str).values, return_inverse=True)[1]
        fine = None
    base = observed.run_realm_cpp(X, xy, seed=seed, n_jobs=4, return_edge_history=True)
    z = base["Z_history"]
    if not name.startswith("S"):
        frozen = np.load(root / "confirm/cache" / f"{name}_{seed}.npz")["z"]
        np.testing.assert_allclose(z, frozen, rtol=1e-7, atol=1e-8)
    A = 0.6 * base["A_s_history"][0] + 0.4 * base["A_e_history"][0]
    T = sparse.diags(1 / A.sum(axis=1).A1) @ A
    anchor = z[0] @ orthogonal_procrustes(z[0], z[-1])[0]
    smooth = z[-1] + 0.75 * (T @ (T @ (anchor - z[-1])))
    gate = reliability(X, seed)
    variants = {"static": z[0], "full": z[-1], "early2": z[2], "diffusion": smooth}
    stats = {}
    for tag, fn in [
        ("reliable", gate),
        ("uniform", lambda ptr, j: float(gate(ptr, j).mean())),
    ]:
        res = gated.run_realm_cpp(X, xy, seed=seed, n_jobs=4, gate=fn)
        assert res["energy_monotone"] and res["cg_converged"]
        variants[tag] = res["Z"]
        stats[tag] = res["edge_accept_rate"]
    edges = graph_edges(xy)
    rows = []
    for tag, v in variants.items():
        p, _ = cluster_embedding(v, mode="leiden_estimated_k", seed=seed)
        for label, truth in [("main", y), ("fine", fine)]:
            if truth is None:
                continue
            result = metrics(truth, p, edges, components(truth, edges))
            rows.append(
                dict(
                    sample=name,
                    donor=donor,
                    seed=seed,
                    variant=tag,
                    target=label,
                    accept=stats.get(tag, np.nan),
                    **result,
                )
            )
    tmp = file.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, sep="\t", index=False)
    tmp.replace(file)
    print(name, seed, flush=True)


if __name__ == "__main__":
    (root / "trial").mkdir(exist_ok=True)
    jobs = [(f"S{i}", s) for i in range(1, 7) for s in (11, 19, 29)]
    jobs += [
        (p.stem, s) for p, d, h in inputs() if d in ("Br5292", "HBRC1") for s in seeds
    ]
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(evaluate, jobs))
    df = pd.concat(
        [pd.read_table(root / "trial" / f"{name}_{seed}.tsv") for name, seed in jobs]
    )
    assert len(df) == 276
    df.to_csv(root / "readouts/pilot.tsv", sep="\t", index=False)
    df.groupby(["donor", "target", "variant"]).mean(numeric_only=True).to_csv(
        root / "readouts/pilot_means.tsv", sep="\t"
    )
