import argparse
import hashlib
import time
from pathlib import Path

import anndata as ad
import numpy as np
from check_environment import feature_mask
import torch
from scipy import sparse
from graph_readout.run_gpu import (
    SEEDS,
    get_all_26_slices,
    _run_graphst,
    _run_sedr,
    _run_stagate,
)

RUNNERS = {"GraphST": _run_graphst, "SEDR": _run_sedr, "STAGATE": _run_stagate}


def signature(a):
    hv = feature_mask(a)
    matrix = a.X[:, hv]
    x = np.asarray(
        matrix.toarray() if sparse.issparse(matrix) else matrix,
        dtype=np.float64,
        order="C",
    )
    ids = np.asarray(a.obs_names, dtype=str)
    xy = np.asarray(a.obsm["spatial"], dtype=np.float64)
    y = np.unique(a.obs.domain.astype(str).to_numpy(), return_inverse=True)[1].astype(
        np.int64
    )
    h = hashlib.sha256()
    for arr in (ids, x, xy, y):
        h.update(arr.tobytes())
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--method", choices=RUNNERS)
    p.add_argument("--cap-mib", type=int, default=3072)
    p.add_argument("--verify-only", action="store_true")
    opts = p.parse_args()
    if not opts.verify_only:
        if not opts.method or torch.cuda.device_count() != 1:
            p.error("Select one method and expose one device")
        device = torch.device("cuda:0")
        cap = opts.cap_mib * 1024**2
        torch.cuda.set_per_process_memory_fraction(
            cap / torch.cuda.get_device_properties(device).total_memory, device
        )
        folder = opts.out / opts.method
        folder.mkdir(parents=True, exist_ok=True)
        torch.set_num_threads(2)
    for sample, cohort, donor, path in get_all_26_slices(opts.data):
        a = ad.read_h5ad(path)
        key = signature(a)
        if opts.verify_only:
            print(sample, key, a.n_obs, a.n_vars, flush=True)
            continue
        for seed in SEEDS:
            target = folder / f"{sample}__{seed}.npz"
            if target.exists():
                with np.load(target) as cached:
                    if (
                        cached["input_hash"].item() != key
                        or cached["method"].item() != opts.method
                        or cached["seed"].item() != seed
                    ):
                        raise ValueError(target)
                continue
            torch.cuda.empty_cache()
            while torch.cuda.mem_get_info(device)[0] < cap + 512 * 1024**2:
                time.sleep(20)
            torch.cuda.reset_peak_memory_stats(device)
            z, seconds = RUNNERS[opts.method](a, seed, device)
            if len(z) != a.n_obs or not np.isfinite(z).all():
                raise ValueError((sample, seed, z.shape))
            tmp = target.with_suffix(".part.npz")
            np.savez(
                tmp,
                sample=sample,
                cohort=cohort,
                donor=donor,
                method=opts.method,
                seed=seed,
                input_hash=key,
                embedding=z,
                seconds=seconds,
            )
            tmp.replace(target)
            print(
                "EXPORTED",
                sample,
                seed,
                z.shape,
                round(seconds, 3),
                torch.cuda.max_memory_reserved(device) // 1024**2,
                flush=True,
            )


if __name__ == "__main__":
    main()
