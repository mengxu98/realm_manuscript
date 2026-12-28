from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy import sparse
from capture import ad, inputs, root, seeds
from local_scan import scan
from score import graph_edges, metrics, components, cluster_embedding


def proposals(base, local, edges):
    i, j = edges
    for k in np.unique(local[base != local]):
        mask = local == k
        assert len(np.unique(base[mask])) == 1
        border = mask[i] ^ mask[j]
        same = base[i[border]] == base[j[border]]
        yield mask, bool(len(same) >= 5 and same.mean() >= 0.8)


def repeatable(mask, others):
    def agrees(options):
        return any(
            np.count_nonzero(mask & v) >= 0.5 * np.count_nonzero(mask | v)
            for v, _ in options
        )

    return sum(agrees(items) for items in others) >= 3


def run(path, donor):
    file = root / "persistence_cache" / f"{path.stem}.tsv"
    if file.exists():
        return pd.read_table(file).to_dict("records")
    data = ad.read_h5ad(path)
    X = data.X[:, data.var.highly_variable.values]
    X = np.asarray(X.toarray() if sparse.issparse(X) else X, dtype=float)
    xy = np.asarray(data.obsm["spatial"], float)
    edges = graph_edges(xy)
    records = []
    for it in (4, 7):
        trials = {}
        for seed in seeds:
            with np.load(root / "confirm/cache" / f"{path.stem}_{seed}.npz") as f:
                v = f["z"][it]
                y = f["y"]
                np.testing.assert_array_equal(xy, f["coords"])
            p, _ = cluster_embedding(v, seed=seed)
            base, local, _, _, _ = scan(X, xy, p, edges, seed)
            trials[seed] = (base, local, list(proposals(base, local, edges)))
        comp = components(y, edges)
        for seed, (base, local, regions) in trials.items():
            candidates = [other[2] for s, other in trials.items() if s != seed]
            pred = {key: base.copy() for key in ("inside", "stable", "both")}
            for mask, inside in regions:
                stable = repeatable(mask, candidates)
                for key, ok in [
                    ("inside", inside),
                    ("stable", stable),
                    ("both", inside and stable),
                ]:
                    if ok:
                        pred[key][mask] = pred[key].max() + 1
            for policy, q in dict(original=base, local=local, **pred).items():
                m = metrics(y, q, edges, comp)
                records.append(
                    dict(
                        sample=path.stem,
                        donor=donor,
                        iteration=it,
                        seed=seed,
                        policy=policy,
                        added=len(np.unique(q)) - len(np.unique(base)),
                        **m,
                    )
                )
    tmp = file.with_suffix(".tmp")
    pd.DataFrame(records).to_csv(tmp, index=False, sep="\t")
    tmp.replace(file)
    print(path.stem, flush=True)
    return records


if __name__ == "__main__":
    (root / "persistence_cache").mkdir(exist_ok=True)
    paths = [(p, d) for p, d, h in inputs() if d in ("Br5292", "HBRC1")]
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(run, p, d) for p, d in paths]
        df = pd.DataFrame([r for job in jobs for r in job.result()])
    assert len(df) == 250
    prev = pd.read_table(root / "readouts/local.tsv")
    prev = prev[
        prev.donor.isin(["HBRC1", "Br5292"])
        & prev.iteration.isin([4, 7])
        & prev.policy.isin(["original", "local"])
        & (prev.target == "main")
    ]
    assert len(prev) == 100
    key = ["sample", "seed", "iteration", "policy"]
    check = df[df.policy.isin(["original", "local"])].merge(
        prev, on=key, validate="one_to_one", suffixes=("", "_prev")
    )
    assert len(check) == 100
    for metric in ["macro", "k", "island_iou", "rare5", "split"]:
        np.testing.assert_allclose(
            check[metric], check[metric + "_prev"], atol=1e-8, equal_nan=True
        )
    df.to_csv(root / "readouts/persistence.tsv", index=False, sep="\t")
    df.groupby(["donor", "iteration", "policy"]).mean(numeric_only=True).to_csv(
        root / "readouts/persistence_means.tsv", sep="\t"
    )
