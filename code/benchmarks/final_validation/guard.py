from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
from benchmark import (
    inputs,
    load,
    save,
    root,
    original,
    seeds,
    heads,
    graph_edges,
    components,
    cluster_embedding,
    metrics,
)
from local_scan import scan
from screen import simulate
from experimental import run_realm_cpp
import numpy as np
import pandas as pd


def run(job):
    sample, seed = job
    if isinstance(sample, tuple) and len(sample) == 4:
        s, j, b, r = sample
        x, xy, y, fine, seed = simulate(s, j, b, 1000000 + r)
        z = run_realm_cpp(x, xy, seed=seed, n_jobs=2)["Z"]
        name = f"S{s}"
        donor = name
        sets = [(7, z)]
    else:
        path, donor, h = sample
        name = path.stem
        x, xy, y, a = load(sample)
        with np.load(original / "confirm/cache" / f"{name}_{seed}.npz") as f:
            sets = [(q, f["z"][q]) for q in (2, 7)]
        fine = None
    edges = graph_edges(xy)
    rows = []
    for i, q in sets:
        p, _ = cluster_embedding(q, seed=seed)
        base, local, pres, _, _ = scan(x, xy, p, edges, seed)
        for target, t in [("main", y), ("fine", fine)]:
            if t is None:
                continue
            c = components(t, edges)
            for method, pred in [("original", p), ("guard", base), ("scan", local)]:
                rows.append(
                    dict(
                        sample=name,
                        donor=donor,
                        seed=seed,
                        iteration=i,
                        method=method,
                        target=target,
                        multi=int(len(np.unique(pred)) > 1),
                        **metrics(t, pred, edges, c),
                    )
                )
    return rows


if __name__ == "__main__":
    sims = [
        ((s, j, b, r), None)
        for s in range(1, 7)
        for j in range(6)
        for b in range(2)
        for r in range(3)
    ]
    real = [(j, s) for j in inputs() if j[1] not in ("HBRC1", "Br5292") for s in seeds]
    with ProcessPoolExecutor(6, mp_context=get_context("spawn")) as pool:
        for name, jobs in [("historical", real), ("sim", sims)]:
            df = pd.DataFrame([x for sub in pool.map(run, jobs) for x in sub])
            if name == "sim":
                full = pd.read_table(root / "out/simulation.tsv").query(
                    "method=='full'"
                )
                v = full.merge(
                    df.query("method=='original'"),
                    on=["seed", "target"],
                    validate="1:1",
                )
                assert len(v) == 252
                np.testing.assert_allclose(v.macro_x, v.macro_y, atol=1e-8)
            save(df, root / f"out/guard_{name}.tsv")
            print(name, len(df), flush=True)
