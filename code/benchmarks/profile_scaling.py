import argparse
import hashlib
import json
import resource
import time
from typing import Tuple

import numpy as np
import realm


def _make_synth(
    n_spots: int, n_genes: int = 2000, n_domains: int = 10, seed: int = 11
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    side = int(np.ceil(np.sqrt(n_spots)))
    gx, gy = np.meshgrid(np.linspace(0.0, 1.0, side), np.linspace(0.0, 1.0, side))
    coords = np.column_stack([gx.ravel(), gy.ravel()])[:n_spots]
    angle = np.arctan2(coords[:, 1] - 0.5, coords[:, 0] - 0.5)
    radius = np.hypot(coords[:, 0] - 0.5, coords[:, 1] - 0.5)
    y = np.floor(((angle + np.pi) / (2.0 * np.pi)) * (n_domains // 2)).astype(
        np.int64
    ) % (n_domains // 2)
    y = y + (radius > 0.32).astype(np.int64) * (n_domains // 2)
    U_low = rng.normal(0.0, 0.25, size=(n_spots, 20)).astype(np.float32)
    centers = rng.normal(0.0, 1.8, size=(n_domains, 20)).astype(np.float32)
    U_low += centers[y]
    W_load = rng.normal(0.0, 1.0 / np.sqrt(20.0), size=(20, n_genes)).astype(np.float32)
    X = np.empty((n_spots, n_genes), dtype=np.float32)
    blk = 8192
    for i0 in range(0, n_spots, blk):
        i1 = min(n_spots, i0 + blk)
        X[i0:i1] = U_low[i0:i1] @ W_load
        X[i0:i1] += rng.normal(0.0, 0.4, size=(i1 - i0, n_genes)).astype(np.float32)
    return X, coords


def main(n):
    x, xy = _make_synth(n)
    pre = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    start = time.perf_counter()
    fit = realm.realm(x, coords=xy, d=20, seed=11, cores=8, check_connectivity=True)
    wall = time.perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    if not (fit.energy_monotone and fit.cg_converged and fit.openmp_threads == 8
            and fit.n_components_init == fit.n_components_final):
        raise ValueError(n)
    print(json.dumps(dict(
        n_spots=n, n_genes=x.shape[1], n_domains=10, seed=11,
        openmp_threads=fit.openmp_threads, cpp_wall_s=wall,
        pre_embed_rss_mb=pre, peak_rss_mb=peak, total_cg_iters=fit.total_cg_iters,
        max_cg_rel_res=fit.trajectory[-1]["max_cg_rel_residual"],
        energy_monotone=fit.energy_monotone, cg_converged=fit.cg_converged,
        n_components_init=fit.n_components_init, n_components_final=fit.n_components_final,
        omega_eff=fit.omega_eff, lam_eff=fit.lam_eff,
        embedding_hash=hashlib.sha256(fit.embedding.tobytes()).hexdigest(),
        input_hash=hashlib.sha256(x.tobytes()).hexdigest(),
    )))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("n", type=int, choices=[5000, 20000, 50000, 100000, 200000])
    main(parser.parse_args().n)

