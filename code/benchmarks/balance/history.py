from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from itertools import combinations
from benchmark import original, inputs, seeds, save, graph_edges, components, metrics
from score import grid, legacy, partitions
from contextual import contextual


def run(item):
    p, donor, _ = item
    dest = Path("history") / (p.stem + ".tsv")
    if dest.exists():
        return pd.read_table(dest)
    rows = []
    pred = {}
    for seed in seeds:
        with np.load(original / "confirm/cache" / f"{p.stem}_{seed}.npz") as f:
            z, xy, y = f["z"], f["coords"], f["y"]
            assert str(f["donor"]) == donor and int(f["seed"]) == seed and len(z) == 8
        edges = graph_edges(xy)
        comp = components(y, edges)
        for name, a in dict(Initial=z[0], REALM=z[-1], **contextual(z[-1], xy)).items():
            best = -2
            for res, g, sil in partitions(a, seed, grid):
                if res in legacy and sil > best:
                    best = sil
                    pred[name, seed] = g
                rows.append(
                    dict(
                        sample=p.stem,
                        donor=donor,
                        seed=seed,
                        method=name,
                        resolution=res,
                        sil=sil,
                        **metrics(y, g, edges, comp),
                    )
                )
        print(p.stem, seed, flush=True)
    df = pd.DataFrame(rows)
    stability = {
        m: np.mean(
            [
                adjusted_rand_score(pred[m, i], pred[m, j])
                for i, j in combinations(seeds, 2)
            ]
        )
        for m in df.method.unique()
    }
    df["auto_stability"] = df.method.map(stability)
    save(df, dest)
    return df


if __name__ == "__main__":
    Path("history").mkdir(exist_ok=True)
    jobs = sorted(inputs(), key=lambda a: -a[0].stat().st_size)
    with ProcessPoolExecutor(max_workers=7, mp_context=get_context("spawn")) as pool:
        df = pd.concat(pool.map(run, jobs), ignore_index=True)
    assert len(df) == 6300
    save(df, Path("history.tsv"))
