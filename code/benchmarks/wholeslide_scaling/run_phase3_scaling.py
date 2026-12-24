import argparse
import json
import resource
import time
from pathlib import Path
from typing import Dict, List
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
import yaml

from realm.iterative_manifold import run_iterative_manifold


def _make_large_synthetic_manifold(n_spots: int, n_genes: int = 2000, n_domains: int = 10, seed: int = 11):
    rng = np.random.default_rng(seed)
    side = int(np.ceil(np.sqrt(n_spots)))
    gx, gy = np.meshgrid(np.linspace(0.0, 1.0, side), np.linspace(0.0, 1.0, side))
    coords = np.column_stack([gx.ravel(), gy.ravel()])[:n_spots]
    angle = np.arctan2(coords[:, 1] - 0.5, coords[:, 0] - 0.5)
    radius = np.hypot(coords[:, 0] - 0.5, coords[:, 1] - 0.5)
    y = (np.floor(((angle + np.pi) / (2.0 * np.pi)) * (n_domains // 2)).astype(np.int64) % (n_domains // 2))
    y = y + (radius > 0.32).astype(np.int64) * (n_domains // 2)
    U_low = rng.normal(0.0, 0.25, size=(n_spots, 20)).astype(np.float32)
    centers = rng.normal(0.0, 1.8, size=(n_domains, 20)).astype(np.float32)
    U_low += centers[y]
    W_load = rng.normal(0.0, 1.0 / np.sqrt(20.0), size=(20, n_genes)).astype(np.float32)
    X = (U_low @ W_load + rng.normal(0.0, 0.4, size=(n_spots, n_genes)).astype(np.float32))
    return X, coords


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--sizes", nargs="+", type=int, default=[5000, 20000, 50000, 100000, 200000])
    parser.add_argument("--real-h5ads", nargs="*", default=[])
    parser.add_argument("--n-genes", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[3]
    frozen = yaml.safe_load((repo_root / "data" / "configs" / "frozen_phase2_params.yaml").read_text())
    params = dict(frozen["parameters"])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []

    for h5_str in args.real_h5ads:
        adata = ad.read_h5ad(h5_str)
        hv = np.asarray(adata.var["highly_variable"].values, dtype=bool)
        X_sub = adata.X[:, hv]
        X = X_sub.toarray().astype(np.float64) if sparse.issparse(X_sub) else np.asarray(X_sub, dtype=np.float64)
        coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
        label = str(adata.obs["slice_id"].iloc[0])
        for warm in (False, True):
            out = run_iterative_manifold(X, coords, variant="A4_FullClosedLoop", warm_start=warm, seed=args.seed, **params)
            rows.append({
                "benchmark": f"real_{label}",
                "n_spots": int(X.shape[0]),
                "n_genes": int(X.shape[1]),
                "warm_start": bool(warm),
                "n_iters_run": int(out["n_iters_run"]),
                "total_cg_iters": int(out["total_cg_iters"]),
                "max_cg_rel_residual": float(out["max_cg_rel_residual"]),
                "energy_monotone": bool(out["energy_monotone"]),
                "n_components_final": int(out["n_components_final"]),
                "wall_seconds": float(out["wall_seconds"]),
                "peak_rss_mb": float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0),
            })
            print(f"REAL {label} warm={warm} cg={out['total_cg_iters']} wall={out['wall_seconds']:.2f}s", flush=True)

    for n_spots in args.sizes:
        t_gen = time.perf_counter()
        X, coords = _make_large_synthetic_manifold(n_spots=n_spots, n_genes=args.n_genes, seed=args.seed)
        gen_s = time.perf_counter() - t_gen
        for warm in (False, True):
            if not warm and n_spots > 50000:
                continue
            out = run_iterative_manifold(X, coords, variant="A4_FullClosedLoop", warm_start=warm, seed=args.seed, **params)
            rows.append({
                "benchmark": f"scale_{n_spots}",
                "n_spots": int(n_spots),
                "n_genes": int(args.n_genes),
                "warm_start": bool(warm),
                "n_iters_run": int(out["n_iters_run"]),
                "total_cg_iters": int(out["total_cg_iters"]),
                "max_cg_rel_residual": float(out["max_cg_rel_residual"]),
                "energy_monotone": bool(out["energy_monotone"]),
                "n_components_final": int(out["n_components_final"]),
                "wall_seconds": float(out["wall_seconds"]),
                "peak_rss_mb": float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0),
            })
            print(
                f"SCALE n={n_spots} warm={warm} gen={gen_s:.1f}s iters={out['n_iters_run']} "
                f"cg={out['total_cg_iters']} res={out['max_cg_rel_residual']:.2e} wall={out['wall_seconds']:.2f}s "
                f"rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0:.1f}MB",
                flush=True,
            )
        del X, coords

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "phase3_scaling_benchmark.tsv", sep="\t", index=False)

    warm_df = df[(df["benchmark"].str.startswith("scale_")) & (df["warm_start"] == True)].sort_values("n_spots")
    fit_alpha = float("nan")
    if len(warm_df) >= 2:
        slope, _ = np.polyfit(np.log(warm_df["n_spots"].values), np.log(warm_df["wall_seconds"].values), 1)
        fit_alpha = float(slope)
    summary = {
        "empirical_scaling_exponent_alpha": fit_alpha,
        "rows": rows,
    }
    (out_dir / "phase3_scaling_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nEMPIRICAL_SCALING_EXPONENT_ALPHA = {fit_alpha:.4f}", flush=True)


if __name__ == "__main__":
    main()
