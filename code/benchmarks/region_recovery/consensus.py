from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from capture import root, inputs, seeds
from score import legacy, graph_edges, components, metrics

base = root / "confirm"


def run(stem):
    with np.load(base / "cache" / f"{stem}.npz") as f:
        seed = int(f["seed"])
        sample = str(f["sample"])
        donor = str(f["donor"])
        z = f["z"][-1]
        edges = graph_edges(f["coords"])
        y = f["y"]
    comp = components(y, edges)
    grid = pd.read_table(base / "scores" / f"{stem}.tsv")
    grid = grid[grid.resolution.isin(legacy)]
    best = grid.loc[grid.groupby("iteration").sil.idxmax()].set_index("iteration")
    assert len(best) == 8
    counts = {"late": int(best.loc[7, "k"]), "median": int(best.loc[1:7, "k"].median())}
    rows = []
    for selector, k in counts.items():
        for head, model in [
            ("kmeans", KMeans(n_clusters=k, n_init=10, random_state=seed)),
            (
                "gmm_diag",
                GaussianMixture(
                    n_components=k, covariance_type="diag", n_init=5, random_state=seed
                ),
            ),
        ]:
            p = model.fit_predict(z)
            assert len(np.unique(p)) == k
            rows.append(
                dict(
                    sample=sample,
                    donor=donor,
                    seed=seed,
                    selector=selector,
                    head=head,
                    converged=int(getattr(model, "converged_", True)),
                    **metrics(y, p, edges, comp),
                )
            )
    return rows


if __name__ == "__main__":
    stems = [
        f"{p.stem}_{s}"
        for p, d, h in inputs()
        if d in ("Br5292", "HBRC1")
        for s in seeds
    ]
    with ProcessPoolExecutor(max_workers=2) as pool:
        df = pd.DataFrame([r for rows in pool.map(run, stems) for r in rows])
    assert len(df) == 100
    df.to_csv(root / "readouts/consensus.tsv", sep="\t", index=False)
    df.groupby(["donor", "selector", "head"]).mean(numeric_only=True).to_csv(
        root / "readouts/consensus_means.tsv", sep="\t"
    )
