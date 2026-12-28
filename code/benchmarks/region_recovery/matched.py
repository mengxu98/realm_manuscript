from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from score import root, graph_edges, components, metrics

base = root / "confirm"
cols = [
    "macro",
    "ari",
    "strict12",
    "rare5",
    "island_iou",
    "island_hit",
    "k",
    "k_error",
    "split",
    "merge",
    "large_kept",
    "false_cut",
    "cut_f1",
]


def run(path):
    raw = pd.read_table(base / "scores" / (path.stem + ".tsv"))
    raw = raw[(raw.resolution > 0) & raw.iteration.isin([0, 7])]
    best = raw.loc[raw.groupby(["iteration", "k"]).sil.idxmax()]
    common = set(best[best.iteration == 0].k) & set(best[best.iteration == 7].k)
    with np.load(path) as f:
        y = f["y"]
        xy = f["coords"]
        z = f["z"]
        seed = int(f["seed"])
        sample = str(f["sample"])
        donor = str(f["donor"])
    edges = graph_edges(xy)
    comp = components(y, edges)
    k = len(np.unique(y))
    rows = []
    for it in [0, 7]:
        fits = {
            "kmeans": KMeans(n_clusters=k, random_state=seed, n_init=10),
            "gmm_diag": GaussianMixture(
                n_components=k, covariance_type="diag", n_init=5, random_state=seed
            ),
            "ward": AgglomerativeClustering(n_clusters=k, linkage="ward"),
        }
        for tag, model in fits.items():
            p = model.fit_predict(z[it])
            assert len(np.unique(p)) == k and getattr(model, "converged_", True)
            rows.append(dict(head=tag, iteration=it, **metrics(y, p, edges, comp)))
        if common:
            equal = best[(best.iteration == it) & best.k.isin(common)]
            assert len(equal) == len(common)
            rows.append(
                dict(head="shared_k", iteration=it, **equal[cols].mean().to_dict())
            )
    return pd.DataFrame(rows).assign(
        sample=sample, donor=donor, seed=seed, common_count=len(common)
    )


if __name__ == "__main__":
    paths = sorted((base / "cache").glob("*.npz"))
    assert len(paths) == 105
    with ProcessPoolExecutor(max_workers=4) as pool:
        df = pd.concat(list(pool.map(run, paths)), ignore_index=True)
    df["group"] = np.where(df.donor.isin(["Br5292", "HBRC1"]), "dev", "historical")
    fields = ["group", "head", "iteration"]
    d = (
        df.groupby(fields + ["donor", "sample"])[cols]
        .mean()
        .groupby(level=[0, 1, 2, 3])
        .mean()
        .reset_index()
    )
    agg = d.groupby(fields)[cols].mean()
    agg["n_donors"] = d.groupby(fields).size()
    agg["pairs"] = df.groupby(fields).size()
    agg["island_donors"] = d.groupby(fields)["island_iou"].count()
    df.to_csv(root / "readouts/matched.tsv", index=False, sep="\t")
    d.to_csv(root / "readouts/matched_donors.tsv", index=False, sep="\t")
    agg.to_csv(root / "readouts/matched_means.tsv", sep="\t")
    print(agg.to_string())
