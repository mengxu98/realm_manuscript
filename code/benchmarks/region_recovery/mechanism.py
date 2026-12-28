from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy import sparse
import fixed
import observed
from capture import ad, inputs, seeds, root
from score import graph_edges, components, metrics, cluster_embedding

cases = {
    "B1_edge": dict(update_basis=False, use_macro=False),
    "B2_edge_basis": dict(use_macro=False),
    "B3_fixed_edges": dict(update_edges=False),
    "B3_no_coupling": dict(update_edges=False, beta=0.0),
    "C1_confidence": dict(macro_conf_c0=20.0),
    "C2_soft": dict(macro_soft_alpha=0.25),
    "C3_shrink": dict(shrink_to_global=True),
}


def run(job):
    path, donor, seed = job
    file = root / "mechanism" / f"{path.stem}_{seed}.tsv"
    if file.exists():
        return
    data = ad.read_h5ad(path)
    X = data.X[:, data.var.highly_variable.values]
    X = np.asarray(X.toarray() if sparse.issparse(X) else X, dtype=float)
    xy = np.asarray(data.obsm["spatial"], float)
    with np.load(root / "confirm/cache" / f"{path.stem}_{seed}.npz") as f:
        y = f["y"]
        z = f["z"]
        np.testing.assert_array_equal(xy, f["coords"])
    edges = graph_edges(xy)
    comp = components(y, edges)
    rows = []

    def add(tag, v):
        p, _ = cluster_embedding(v, seed=seed)
        rows.append(
            dict(
                sample=path.stem,
                donor=donor,
                seed=seed,
                variant=tag,
                **metrics(y, p, edges, comp),
            )
        )

    add("B0_static", z[0])
    add("B4_full", z[-1])
    for name, options in cases.items():
        model = fixed if name.startswith("B3") else observed
        res = model.run_realm_cpp(X, xy, seed=seed, n_jobs=4, **options)
        assert res["energy_monotone"] and res["cg_converged"], (name, seed, path)
        add(name, res["Z"])
    res = observed.run_realm_cpp(
        X,
        xy,
        seed=seed,
        n_jobs=4,
        max_iters=17,
        energy_tol=0.0,
        subspace_tol=0.0,
        return_edge_history=True,
    )
    assert res["energy_monotone"] and res["cg_converged"]
    np.testing.assert_allclose(z, np.stack(res["Z_history"][:8]), atol=1e-8, rtol=1e-7)
    for it in [12, 16]:
        add(f"long_{it}", res["Z_history"][it])
    tmp = file.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, sep="\t", index=False)
    tmp.replace(file)
    print(path.stem, seed, flush=True)


if __name__ == "__main__":
    (root / "mechanism").mkdir(exist_ok=True)
    jobs = [
        (p, d, s) for p, d, h in inputs() if d in ("Br5292", "HBRC1") for s in seeds
    ]
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(run, jobs))
    df = pd.concat(
        [pd.read_table(root / "mechanism" / f"{p.stem}_{s}.tsv") for p, d, s in jobs]
    )
    assert len(df) == 275
    df.to_csv(root / "readouts/mechanism.tsv", sep="\t", index=False)
    df.groupby(["donor", "variant"]).mean(numeric_only=True).to_csv(
        root / "readouts/mechanism_means.tsv", sep="\t"
    )
