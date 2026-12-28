from concurrent.futures import ProcessPoolExecutor
from time import monotonic
import numpy as np
import pandas as pd
from capture import root
from local_scan import scan
from score import graph_edges, components, metrics, cluster_embedding
import observed

sizes = (6, 12, 25, 50, 125, 250)
out = root / "screen"
jobs = [
    (s, j, b, r)
    for r in range(10)
    for j in range(6)
    for b in range(2)
    for s in range(1, 7)
]


def simulate(s, j, b, r):
    n = sizes[j]
    seed = 500000 + 10000 * s + 100 * j + 10 * b + r
    rng = np.random.default_rng(seed)
    xy = np.indices((50, 50)).reshape(2, -1).T.astype(float)
    x, y = xy.T
    state = (x >= 30).astype(int)
    target = np.zeros(len(x), bool)

    def closest(a, c, m):
        d = (x - a) ** 2 + (y - c) ** 2 + rng.uniform(0, 0.001, len(x))
        target[np.argsort(d)[:m]] = True

    effect = (0.65, 1.1)[b]
    if s in (1, 6):
        closest(rng.integers(10, 20), rng.integers(11, 39), n)
    elif s == 2:
        target[np.argsort(100 * np.abs(x - 14.01) + np.abs(y - 24.51))[:n]] = True
    elif s == 3:
        closest(8, 11, n // 2)
        closest(20, 37, n - n // 2)
    elif s == 4:
        state[:] = 0
    elif s == 5:
        state[:] = 0
        target[rng.choice(len(x), n, replace=False)] = True
    if s != 4:
        assert target.sum() == n
    fine = None
    if s == 6:
        fine = state.copy()
        fine[target] = 2
        effect = (0.45, 0.75)[b]
    elif s <= 3:
        state[target] = 2
    g = 500
    latent = rng.normal(0, 0.25, (len(x), 8)) @ rng.normal(0, 0.28, (8, g))
    mu = rng.normal(-1, 0.65, g) + latent
    mu[state == 1, :65] += 1.05
    if s == 4:
        mu[:, :65] += (0.5 + 0.3 * j) * (
            x[:, None] / 49 if b == 0 else 0.5 * (1 - np.cos(np.pi * x[:, None] / 49))
        )
    elif s == 5:
        mu[target, 65:130] += rng.normal(0, effect, (n, 65))
    else:
        mu[target, 65:130] += effect
    mu += rng.normal(0, 0.35, (len(x), 1))
    counts = rng.poisson(rng.gamma(3.0, np.exp(mu) / 3.0))
    X = np.log1p(counts * (1e4 / np.maximum(1, counts.sum(axis=1, keepdims=True))))
    return X, xy, state, fine, seed


def run(job):
    s, j, b, r = job
    file = out / f"S{s}_{j}_{b}_{r}.tsv"
    if file.exists():
        return
    X, xy, y, fine, seed = simulate(*job)
    result = observed.run_realm_cpp(
        X, xy, seed=seed, n_jobs=4, return_edge_history=True
    )
    assert result["energy_monotone"] and result["cg_converged"]
    edges = graph_edges(xy)
    z = result["Z_history"]
    assert len(z) == 8
    p0, _ = cluster_embedding(z[0], seed=seed)
    p7, _ = cluster_embedding(z[7], seed=seed)
    base, local, present, signal, noise = scan(X, xy, p7, edges, seed)
    rows = []
    for label, truth in [("main", y), ("fine", fine)]:
        if truth is None:
            continue
        comp = components(truth, edges)
        for tag, pred in [
            ("static", p0),
            ("full", p7),
            ("null_check", base),
            ("local", local),
        ]:
            m = metrics(truth, pred, edges, comp)
            rows.append(
                dict(
                    scenario=f"S{s}",
                    level=j,
                    condition=b,
                    replicate=r,
                    seed=seed,
                    target=label,
                    variant=tag,
                    present=present,
                    **m,
                )
            )
    tmp = file.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, sep="\t", index=False, float_format="%.9g")
    tmp.replace(file)


if __name__ == "__main__":
    out.mkdir(exist_ok=True)
    assert len(set(jobs)) == 720
    start = monotonic()
    with ProcessPoolExecutor(max_workers=6) as pool:
        for i, _ in enumerate(pool.map(run, jobs), 1):
            if i % 12 == 0:
                print(i, round(monotonic() - start, 1), flush=True)
    df = pd.concat(
        [pd.read_table(out / f"S{s}_{j}_{b}_{r}.tsv") for s, j, b, r in jobs]
    )
    assert len(df) == 3360 and df.seed.nunique() == 720
    keys = ["scenario", "target", "variant"]
    assert (df.groupby(keys + ["level", "condition"]).size() == 10).all()
    df["multi"] = (df.k > 1).astype(int)
    df.to_csv(root / "readouts/screen.tsv", sep="\t", index=False, float_format="%.9g")
    for suffix, extra in [("means", []), ("cells", ["level", "condition"])]:
        df.groupby(keys + extra).mean(numeric_only=True).to_csv(
            root / f"readouts/screen_{suffix}.tsv", sep="\t", float_format="%.9g"
        )
