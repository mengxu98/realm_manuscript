import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import realm
from check_environment import feature_mask, require_frozen_realm
from g5_protocol import G5_VERSION, fuzzy_graph, predict
from run_unified_g5 import _partition_metrics, _spatial_adj
from scipy import sparse

from graph_readout.run_gpu import SEEDS, get_all_26_slices


def run(spec):
    sample, cohort, donor, source, cache = spec
    a = ad.read_h5ad(source)
    raw = a.X[:, feature_mask(a)]
    x = np.asarray(raw.toarray() if sparse.issparse(raw) else raw, dtype=np.float64, order="C")
    xy = np.asarray(a.obsm["spatial"], dtype=np.float64)
    rows = []
    adj = _spatial_adj(xy)
    for seed in SEEDS:
        with np.load(cache / f"{sample}__{seed}.npz") as saved:
            np.testing.assert_array_equal(xy, saved["xy"])
            y = saved["y"]
            z = saved["REALM"]
            input_hash = saved["input_hash"].item()
        fit = realm.realm(
            x, coords=xy, seed=seed, d=20, cores=2, check_connectivity=True,
            spatial_noise_kappa=0.0,
        )
        diff = np.max(np.abs(z - fit.embedding))
        if fit.r2_self >= 0.19 and diff != 0:
            raise ValueError((sample, seed, diff))
        for weight, emb in [(1.5, z), (0.0, fit.embedding)]:
            graph = fuzzy_graph(emb, seed=seed)
            p = predict(emb, graph, "auto_leiden", seed)[0]
            metrics = _partition_metrics(y, p, adj)
            rows.append(dict(
                sample=sample, cohort=cohort, donor=donor, seed=seed,
                input_hash=input_hash, spatial_noise_kappa=weight,
                r2_self=fit.r2_self, max_embedding_change=diff,
                labels_sha256=sha256(p.astype("<i4").tobytes()).hexdigest(),
                **metrics,
            ))
    print(sample, len(rows), flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if G5_VERSION != "g5-strict":
        raise ValueError("Expected the strict downstream protocol")
    parser = argparse.ArgumentParser()
    parser.add_argument("processed", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    require_frozen_realm()
    specs = [(*s, args.cache) for s in get_all_26_slices(args.processed)]
    if realm.__version__ != "0.5.0" or realm.REALMConfig().spatial_noise_kappa != 1.5 or len(specs) != 26 or not all(s[3].is_file() for s in specs):
        raise ValueError("Check the package and input data")
    with ProcessPoolExecutor(max_workers=6) as pool:
        df = pd.concat(pool.map(run, specs), ignore_index=True)
    df.to_csv(args.output, sep="\t", index=False, mode="x")
