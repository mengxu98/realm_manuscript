import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from benchmark import (
    inputs,
    save,
    evaluate,
    root,
    original,
    seeds,
    heads,
    graph_edges,
    components,
)


def collect(job):
    p, donor, h = job
    rows = []
    traces = []
    d = root / "predictions" / p.stem
    d.mkdir(exist_ok=True, parents=True)
    for seed in seeds:
        with np.load(original / "confirm/cache" / f"{p.stem}_{seed}.npz") as f:
            assert str(f["sha"]) == h
            y = f["y"]
            edges = graph_edges(f["coords"])
            comp = components(y, edges)
            z = f["z"]
            history = json.loads(str(f["trajectory"]))
        assert len(z) == len(history)
        for t in history:
            assert 0 < t["max_cg_rel_residual"] <= 1e-6
            traces.append(dict(sample=p.stem, donor=donor, seed=seed, **t))
        labels = {}
        for method, q in [("REALM", z[-1]), ("Initial", z[0])]:
            for head in heads:
                pred, m = evaluate(q, y, seed, head, edges, comp)
                labels[method + "_" + head] = pred
                rows.append(
                    dict(
                        sample=p.stem,
                        donor=donor,
                        seed=seed,
                        method=method,
                        head=head,
                        **m,
                    )
                )
        np.savez_compressed(d / f"pred_{seed}.npz", **labels)
    print(p.stem, flush=True)
    return rows, traces


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        res = list(pool.map(collect, inputs()))
    scores = pd.DataFrame([row for rows, _ in res for row in rows])
    assert len(scores) == 840
    save(scores, root / "out/endpoints.tsv")
    save(
        pd.DataFrame([row for _, tr in res for row in tr]),
        root / "out/trajectories.tsv",
    )
