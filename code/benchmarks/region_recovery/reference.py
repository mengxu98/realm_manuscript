from pathlib import Path
import zipfile
import warnings
import subprocess
from typing import Optional, Union
import numpy as np
import pandas as pd
import scipy.sparse as sps
from scipy.sparse import spdiags
from scipy.spatial import Delaunay
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm
from capture import ad, inputs, seeds, root
from score import graph_edges, components, metrics, cluster_embedding

refs = root / "refs"
wheel = root / "packages/cellcharter-0.3.5-py3-none-any.whl"
from gpca import Run_GPCA


def cellcharter():
    src = zipfile.ZipFile(wheel).read("cellcharter/gr/_aggr.py").decode()
    code = src[src.index("def _aggregate_mean") : src.index("@d.dedent")]
    ctx = dict(
        np=np,
        sps=sps,
        spdiags=spdiags,
        warnings=warnings,
        tqdm=tqdm,
        Optional=Optional,
        Union=Union,
    )
    exec(compile(code, "cellcharter/gr/_aggr.py", "exec"), ctx)
    return ctx["_aggregate_neighbors"]


def delaunay(x):
    links = Delaunay(x).vertex_neighbor_vertices
    g = sps.csr_matrix(
        (np.ones(len(links[1])), links[1], links[0]), shape=(len(x), len(x))
    ).tocoo()
    d = np.linalg.norm(x[g.row] - x[g.col], axis=1)
    g.data = d <= np.quantile(d, 0.99)
    g.eliminate_zeros()
    return g.tocsr()


def main():
    refs.mkdir(exist_ok=True)
    agg = cellcharter()
    pilot = {
        "her2st_A1",
        "her2st_B1",
        "her2st_H1",
        "hbrc1_visium_blockA_sec1",
        "maynard_dlpfc_151507",
        "maynard_dlpfc_151673",
    }
    paths = []
    for path, donor, _ in inputs():
        if path.stem not in pilot:
            continue
        d = refs / path.stem
        d.mkdir(exist_ok=True)
        a = ad.read_h5ad(path)
        coords = np.array(a.obsm["spatial"], float)
        X = a.X[:, a.var.highly_variable.values]
        X = np.asarray(X.toarray() if sps.issparse(X) else X, dtype=float, order="C")
        assert X.shape[1] == 2000
        np.savetxt(d / "coords.tsv", coords)
        X.tofile(d / "expr.bin")
        if not (d / "bank0.8_53.bin").exists():
            paths.append(d)
    if paths:
        subprocess.run(["Rscript", "--vanilla", root / "banksy.R", *paths], check=True)
    rows = []
    for path, donor, h in inputs():
        if path.stem not in pilot:
            continue
        d = refs / path.stem
        coords = np.loadtxt(d / "coords.tsv")
        X = np.fromfile(d / "expr.bin").reshape(len(coords), -1)
        y = np.load(root / "cache" / (path.stem + "_11.npz"))["y"]
        edges = graph_edges(coords)
        comp = components(y, edges)
        adj = delaunay(coords)
        Z, _ = Run_GPCA(
            ad.AnnData(X - X.mean(axis=0)),
            location=coords,
            platform="ST" if path.stem.startswith("her2st") else "Visium",
            n_components=20,
            mode="exact",
            _lambda=0.5,
        )
        for seed in seeds:
            pcs = PCA(n_components=20, random_state=seed).fit_transform(X)
            cc = StandardScaler().fit_transform(agg(adj, pcs, [0, 1, 2, 3], ["mean"]))
            emb = {"GraphPCA_exact": np.asarray(Z), "CellCharter_aggregate": cc}
            for lam in (0.2, 0.8):
                emb[f"Banksy_{lam}"] = np.fromfile(d / f"bank{lam}_{seed}.bin").reshape(
                    len(y), 20
                )
            for method, z in emb.items():
                for head in ["leiden_estimated_k", "leiden_exact_k"]:
                    pred, _ = cluster_embedding(
                        z,
                        mode=head,
                        n_clusters=len(np.unique(y))
                        if head == "leiden_exact_k"
                        else None,
                        seed=seed,
                    )
                    rows.append(
                        dict(
                            sample=path.stem,
                            donor=donor,
                            seed=seed,
                            method=method,
                            head=head,
                            **metrics(y, pred, edges, comp),
                        )
                    )
        print(path.stem, len(rows), flush=True)
    assert len(rows) == 240
    pd.DataFrame(rows).to_csv(
        root / "readouts/reference_pilot.tsv", sep="\t", index=False
    )


if __name__ == "__main__":
    main()
