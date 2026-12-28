from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from benchmark import (
    inputs,
    load,
    save,
    evaluate,
    root,
    original,
    seeds,
    heads,
    graph_edges,
    components,
)
from pilot import reliability
from experimental import run_realm_cpp, _load_realm_cpp_lib


def options(tag, x, seed):
    if tag == "local":
        return dict(gate=reliability(x, seed))
    if tag == "both":
        return dict(gate=reliability(x, seed), anchor_weight=0.5)
    return dict(
        full={},
        low05=dict(anchor_weight=0.5),
        low2=dict(anchor_weight=2.0),
        exact=dict(edge_update_mode="exact_grad"),
        expr=dict(omega=0.0),
        spatial=dict(omega=1.0),
        fixedrank=dict(adaptive_rank=False),
        uncoupled=dict(beta=0.0),
        tube=dict(trust_tube_B=1.0),
        basis=dict(update_edges=False, use_macro=False),
        no_basis=dict(update_basis=False),
        no_affine=dict(use_macro=False),
        no_iter=dict(max_iters=1),
    )[tag]


tags = (
    "full",
    "low05",
    "low2",
    "local",
    "both",
    "tube",
    "exact",
    "expr",
    "spatial",
    "fixedrank",
    "uncoupled",
    "basis",
    "no_basis",
    "no_affine",
    "no_iter",
)


def evaluate_one(task):
    job, seed = task
    p, donor, h = job
    dest = root / "development" / f"{p.stem}_{seed}.tsv"
    if dest.exists():
        return pd.read_table(dest)
    x, xy, y, a = load(job)
    edges = graph_edges(xy)
    comp = components(y, edges)
    rows = []
    for tag in tags:
        res = run_realm_cpp(x, xy, seed=seed, n_jobs=4, **options(tag, x, seed))
        assert (
            res["energy_monotone"]
            and res["cg_converged"]
            and res["n_components_init"] == res["n_components_final"]
        ), (p, seed, tag)
        if tag in ("full", "no_iter"):
            with np.load(original / "confirm/cache" / f"{p.stem}_{seed}.npz") as f:
                np.testing.assert_allclose(
                    res["Z"], f["z"][-1 if tag == "full" else 0], rtol=1e-7, atol=1e-8
                )
        pred, m = evaluate(res["Z"], y, seed, heads[0], edges, comp)
        rows.append(
            dict(
                sample=p.stem,
                donor=donor,
                seed=seed,
                method=tag,
                seconds=res["wall_seconds"],
                accept=res["edge_accept_rate"],
                rejects=res["global_rejects"],
                **m,
            )
        )
    print(p.stem, seed, flush=True)
    df = pd.DataFrame(rows)
    save(df, dest)
    return df


if __name__ == "__main__":
    _load_realm_cpp_lib()
    (root / "development").mkdir(exist_ok=True)
    jobs = [(j, s) for j in inputs() if j[1] in ("HBRC1", "Br5292") for s in seeds]
    with ProcessPoolExecutor(max_workers=4) as pool:
        df = pd.concat(list(pool.map(evaluate_one, jobs)), ignore_index=True)
    assert len(df) == len(tags) * 25
    save(df, root / "out/development.tsv")
    save(
        df.groupby(["donor", "method"]).mean(numeric_only=True).reset_index(),
        root / "out/development_means.tsv",
    )
