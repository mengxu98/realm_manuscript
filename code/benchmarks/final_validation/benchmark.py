from multiprocessing import get_context
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import subprocess
import numpy as np
import pandas as pd
from scipy import sparse
from capture import ad, inputs, seeds, root as original
from score import graph_edges, components, metrics, cluster_embedding
from reference import Run_GPCA, cellcharter, delaunay, StandardScaler, PCA
from sklearn.metrics import normalized_mutual_info_score

root = Path(__file__).resolve().parent
heads = ("leiden_estimated_k", "leiden_exact_k", "kmeans_oracle_k", "gmm_oracle_k")


def matrix(x):
    return np.asarray(x.toarray() if sparse.issparse(x) else x, dtype=float, order="C")


def load(job):
    p, donor, _ = job
    a = ad.read_h5ad(p)
    hv = a.var.highly_variable.values.astype(bool)
    x = matrix(a.X[:, hv])
    xy = np.array(a.obsm["spatial"], float)
    y = np.unique(a.obs.domain.astype(str).values, return_inverse=True)[1]
    return x, xy, y, a


def save(df, path):
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, sep="\t", index=False, float_format="%.10g")
    tmp.replace(path)


def banksy(d, x, xy, ss=seeds):
    d.mkdir(parents=True, exist_ok=True)
    np.savetxt(d / "coords.tsv", xy)
    x.tofile(d / "expr.bin")
    subprocess.run(
        [
            "Rscript",
            "--vanilla",
            root / "banksy.R",
            d,
            str(x.shape[1]),
            ",".join(map(str, ss)),
        ],
        check=True,
    )


def fit(x, xy, d, platform, ss=seeds):
    if not (d / "done").exists():
        banksy(d, x, xy, ss)
        (d / "done").write_text("ok\n")
    gp, _ = Run_GPCA(
        ad.AnnData(x - x.mean(0)),
        location=xy,
        platform=platform,
        n_components=20,
        mode="exact",
        _lambda=0.5,
    )
    agg = cellcharter()
    adj = delaunay(xy)
    for seed in ss:
        pcs = PCA(n_components=20, random_state=seed).fit_transform(x)
        emb = {
            "GraphPCA": np.asarray(gp),
            "CellCharter_agg": StandardScaler().fit_transform(
                agg(adj, pcs, [0, 1, 2, 3], ["mean"])
            ),
            "PCA": pcs,
        }
        for lam in (0.2, 0.8):
            emb[f"BANKSY_{lam}"] = np.fromfile(d / f"bank{lam}_{seed}.bin").reshape(
                len(x), 20
            )
        yield seed, emb


def evaluate(z, y, seed, head, edges, comp):
    p, meta = cluster_embedding(
        z,
        mode=head,
        n_clusters=None if head == heads[0] else len(np.unique(y)),
        seed=seed,
    )
    assert head == heads[0] or len(np.unique(p)) == len(np.unique(y))
    return p, dict(
        **metrics(y, p, edges, comp),
        nmi=normalized_mutual_info_score(y, p),
        post=meta.get("post_action", "none"),
    )


def bench(job):
    p, donor, _ = job
    d = root / "refs" / p.stem
    file = d / "scores.tsv"
    if file.exists():
        return pd.read_table(file)
    x, xy, y, a = load(job)
    edges = graph_edges(xy)
    comp = components(y, edges)
    old = original / "refs" / p.stem
    if (old / "bank0.8_53.bin").exists():
        np.testing.assert_array_equal(np.fromfile(old / "expr.bin"), x.ravel())
        np.testing.assert_allclose(np.loadtxt(old / "coords.tsv"), xy)
        d.mkdir(exist_ok=True)
        for f in old.glob("bank*.bin"):
            (d / f.name).write_bytes(f.read_bytes())
        (d / "done").write_text("previous Banksy embeddings\n")
    rows = []
    for seed, emb in fit(x, xy, d, "ST" if p.stem.startswith("her2st") else "Visium"):
        labels = {}
        for method, z in emb.items():
            for head in heads:
                pred, res = evaluate(z, y, seed, head, edges, comp)
                labels[method + "_" + head] = pred
                rows.append(
                    dict(
                        sample=p.stem,
                        donor=donor,
                        seed=seed,
                        method=method,
                        head=head,
                        **res,
                    )
                )
        np.savez_compressed(d / f"pred_{seed}.npz", **labels)
    df = pd.DataFrame(rows)
    assert len(df) == 100
    save(df, file)
    print("done", p.stem, flush=True)
    return df


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        df = pd.concat(list(pool.map(bench, inputs())), ignore_index=True)
    assert (
        len(df) == 2100
        and not df.duplicated(["sample", "seed", "method", "head"]).any()
    )
    save(df, root / "out/references.tsv")
    print(len(df))
