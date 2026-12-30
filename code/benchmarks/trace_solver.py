import argparse
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import realm
from check_environment import feature_mask, require_frozen_realm
from scipy import sparse

from graph_readout.run_gpu import SEEDS, get_all_26_slices


def run(spec):
    sample, cohort, donor, source, cache, code_hash = spec
    header = Path(realm.__file__).resolve().parent / "csrc/realm_fit.h"
    header_hash = sha256(header.read_bytes()).hexdigest()
    a = ad.read_h5ad(source)
    raw = a.X[:, feature_mask(a)]
    x = np.asarray(raw.toarray() if sparse.issparse(raw) else raw, dtype=np.float64, order="C")
    xy = np.asarray(a.obsm["spatial"], dtype=np.float64)
    rows = []
    for seed in SEEDS:
        result = realm.realm(x, coords=xy, seed=seed, d=20, cores=2, check_connectivity=True)
        if len(result.trajectory) != result.n_iters_run + 1 or not result.n_iters_run:
            raise ValueError((sample, seed, result.n_iters_run))
        with np.load(cache / f"{sample}__{seed}.npz") as saved:
            difference = np.max(np.abs(saved["REALM"] - result.embedding))
            input_hash = saved["input_hash"].item()
        for it, item in enumerate(result.trajectory[1:], 1):
            prior = result.trajectory[it - 1]["energy"]
            proposal = item["proposal"]
            alpha = item["edge_step"]
            edge = alpha > 0
            tag = item["membership_source"]
            rejected = item["rollback"]
            if rejected != (not np.isfinite(proposal) or proposal > prior + 1e-8):
                raise ValueError((sample, seed, it))
            if item["iter"] != it or item["energy"] != (prior if rejected else proposal):
                raise ValueError(item)
            rows.append(dict(sample=sample, cohort=cohort, donor=donor, seed=seed,
                             iteration=it, input_hash=input_hash, implementation_hash=code_hash,
                             implementation_scope="manifest", solver_header_hash=header_hash,
                             prior=prior, proposal=proposal, recorded=item["energy"],
                             rollback=int(rejected), edge_accepted=int(edge), edge_step=alpha,
                             membership_source=tag, cg_converged=int(result.cg_converged),
                             cg_residual=item["max_cg_rel_residual"],
                             components_ok=int(result.n_components_init == item["n_components"]),
                             embedding_max_abs_diff=difference))
    print(sample, len(rows), flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("processed", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    implementation = require_frozen_realm()
    specs = [(*s, args.cache, implementation) for s in get_all_26_slices(args.processed)]
    if realm.__version__ != "0.5.0" or len(specs) != 26 or not all(s[3].is_file() for s in specs):
        raise ValueError("Check the package and input data")
    with ProcessPoolExecutor(max_workers=6) as pool:
        df = pd.concat(pool.map(run, specs), ignore_index=True)
    df.to_csv(args.output, sep="\t", index=False, mode="x")
    print(df[["rollback", "edge_accepted", "edge_step", "cg_converged", "components_ok",
              "embedding_max_abs_diff"]].describe().to_string())
