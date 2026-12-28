from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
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
    cluster_embedding,
    metrics,
)
from optimize import options
from experimental import run_realm_cpp
from screen import simulate


def ablate(job):
    item, seed = job
    p, donor, h = item
    file = root / "ablations" / f"{p.stem}_{seed}.tsv"
    if file.exists():
        return pd.read_table(file)
    x, xy, y, a = load(item)
    edges = graph_edges(xy)
    comp = components(y, edges)
    rows = []
    for tag in (
        "expr",
        "spatial",
        "fixedrank",
        "uncoupled",
        "basis",
        "no_basis",
        "no_affine",
        "no_edges",
        "edge_only",
    ):
        kw = (
            dict(update_edges=False)
            if tag == "no_edges"
            else dict(use_macro=False, update_basis=False)
            if tag == "edge_only"
            else options(tag, x, seed)
        )
        res = run_realm_cpp(x, xy, seed=seed, n_jobs=2, **kw)
        assert (
            res["energy_monotone"]
            and res["cg_converged"]
            and res["n_components_init"] == res["n_components_final"]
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
    df = pd.DataFrame(rows)
    save(df, file)
    print(p.stem, seed, flush=True)
    return df


def simulate_one(job):
    s, j, b, r = job
    file = root / "sim" / f"S{s}_{j}_{b}_{r}.tsv"
    if file.exists():
        return pd.read_table(file)
    x, xy, y, fine, seed = simulate(s, j, b, 1000000 + r)
    edges = graph_edges(xy)
    rows = []
    for tag in ("full", "low05", "both", "tube", "exact", "local"):
        res = run_realm_cpp(
            x, xy, seed=seed, n_jobs=2, audit=True, **options(tag, x, seed)
        )
        assert (
            res["energy_monotone"]
            and res["cg_converged"]
            and res["n_components_init"] == res["n_components_final"]
        )
        zs = {tag: res["Z"]}
        if tag == "full":
            zs["Initial"] = res["inspection"]["Z0"]
        for name, z in zs.items():
            pred, _ = cluster_embedding(z, mode=heads[0], seed=seed)
            for target, label in [("main", y), ("fine", fine)]:
                if label is None:
                    continue
                rows.append(
                    dict(
                        scenario=s,
                        level=j,
                        condition=b,
                        replicate=r,
                        target=target,
                        seed=seed,
                        method=name,
                        **metrics(label, pred, edges, components(label, edges)),
                    )
                )
    df = pd.DataFrame(rows)
    save(df, file)
    return df


if __name__ == "__main__":
    for sub in ("ablations", "sim"):
        (root / sub).mkdir(exist_ok=True)
    with ProcessPoolExecutor(7, mp_context=get_context("spawn")) as pool:
        jobs = [
            (j, s) for j in inputs() if j[1] not in ("HBRC1", "Br5292") for s in seeds
        ]
        df = pd.concat(list(pool.map(ablate, jobs)), ignore_index=True)
        assert len(df) == 720
        save(df, root / "out/ablations.tsv")
        sims = [
            (s, j, b, r)
            for s in range(1, 7)
            for j in range(6)
            for b in range(2)
            for r in range(3)
        ]
        df = pd.concat(list(pool.map(simulate_one, sims)), ignore_index=True)
        assert len(df) == 7 * 7 * 6 * 2 * 3 and df.seed.nunique() == 216
        save(df, root / "out/simulation.tsv")
