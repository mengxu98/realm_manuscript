import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import resource
from pathlib import Path
from typing import Dict, List, Tuple
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
import yaml

from baselines.adaptive_graph import run_adaptive_spectral_clr, run_denoise_regraph_2step
from baselines.classical_manifold import (
    run_diffusion_maps,
    run_laplacian_eigenmaps,
    run_pca_baseline,
    run_spectral_clustering_embedding,
)
from baselines.spatial_linear import run_banksy, run_graphpca
from eval.clustering_heads import cluster_embedding
from eval.metrics import evaluate_prediction_bundle
from eval.phase1_diagnostics import (
    compute_embedding_frozen_graph_diagnostics,
    diagnose_static_openloop_graphs,
)
from realm.sparse_solver import build_symmetric_knn_affinity


def _load_slice_arrays(h5ad_path: Path) -> Dict[str, object]:
    adata = ad.read_h5ad(h5ad_path)
    hv_mask = np.asarray(adata.var["highly_variable"].values, dtype=bool)
    X_sub = adata.X[:, hv_mask]
    X = X_sub.toarray().astype(np.float64) if sparse.issparse(X_sub) else np.asarray(X_sub, dtype=np.float64)
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    y_true = np.asarray(adata.obs["domain"].astype(str).values)
    return {
        "X": X,
        "coords": coords,
        "y_true": y_true,
        "dataset": str(adata.obs["dataset"].iloc[0]),
        "donor_id": str(adata.obs["donor_id"].iloc[0]),
        "slice_id": str(adata.obs["slice_id"].iloc[0]),
        "tier": str(adata.obs["tier"].iloc[0]),
        "contiguous_domains": bool(adata.uns.get("contiguous_domains", False)),
    }


def _run_method(method: str, X: np.ndarray, coords: np.ndarray, seed: int) -> Dict[str, object]:
    if method == "PCA":
        return run_pca_baseline(X, d=20, seed=seed)
    if method == "LE_Expr":
        return run_laplacian_eigenmaps(X, coords, coupled=False, d=20, seed=seed)
    if method == "LE_Coupled":
        return run_laplacian_eigenmaps(X, coords, coupled=True, d=20, seed=seed)
    if method == "DiffusionMaps":
        return run_diffusion_maps(X, coords, d=20, seed=seed)
    if method == "Spectral_Coupled":
        return run_spectral_clustering_embedding(X, coords, d=20, seed=seed)
    if method == "GraphPCA":
        return run_graphpca(X, coords, lam=2.0, d=20, seed=seed)
    if method == "BANKSY":
        return run_banksy(X, coords, lam_m=0.8, d=20, seed=seed)
    if method == "DenoiseRegraph_2Step":
        return run_denoise_regraph_2step(X, coords, lam=2.0, d=20, seed=seed)
    if method == "AdaptiveSpectral_CLR":
        return run_adaptive_spectral_clr(X, coords, d=20, n_iters=5, seed=seed)
    if method == "STAGATE_GPU":
        from baselines.deep_spatial_gpu import run_stagate_gpu

        return run_stagate_gpu(X, coords, k_spat=6, seed=seed)
    if method == "GraphST_GPU":
        from baselines.deep_spatial_gpu import run_graphst_gpu

        return run_graphst_gpu(X, coords, k_spat=6, seed=seed)
    raise ValueError(f"Unknown method: {method}")


def _process_one_slice(
    task: Tuple[str, str, List[str], List[int], float, float]
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    h5_str, suite, methods, seeds, thin_thr, mcr2_eps2 = task
    item = _load_slice_arrays(Path(h5_str))
    X = item["X"]
    coords = item["coords"]
    y_true = item["y_true"]
    n_true = int(len(np.unique(y_true)))
    ref_adj = build_symmetric_knn_affinity(coords, k=6)
    contig = bool(item["contiguous_domains"])

    rows: List[Dict[str, object]] = []
    openloop_rows: List[Dict[str, object]] = []
    if suite == "cpu":
        pca30 = run_pca_baseline(X, d=min(30, X.shape[1]), seed=11)["Z"]
        diag = diagnose_static_openloop_graphs(pca30, coords, y_true, k_spat=6, k_expr=15, seed=11)
        diag.update({
            "dataset": item["dataset"],
            "donor_id": item["donor_id"],
            "slice_id": item["slice_id"],
            "contiguous_domains": contig,
        })
        openloop_rows.append(diag)

    for method in methods:
        for seed in seeds:
            res = _run_method(method, X, coords, seed=seed)
            Z = res["Z"]
            fdiag = compute_embedding_frozen_graph_diagnostics(Z, y_true, ref_adj, n_null=100, seed=seed)
            for head_mode in ("leiden_estimated_k", "gmm_oracle_k"):
                y_pred, _ = cluster_embedding(
                    Z,
                    mode=head_mode,
                    n_clusters=n_true if head_mode == "gmm_oracle_k" else None,
                    seed=seed,
                )
                metrics = evaluate_prediction_bundle(
                    y_true,
                    y_pred,
                    Z,
                    ref_adj=ref_adj,
                    contiguous_domains=contig,
                    thin_fraction_threshold=thin_thr,
                    mcr2_eps2=mcr2_eps2,
                    seed=seed,
                )
                rows.append({
                    "suite": suite,
                    "method": method,
                    "clustering_head": head_mode,
                    "dataset": item["dataset"],
                    "donor_id": item["donor_id"],
                    "slice_id": item["slice_id"],
                    "contiguous_domains": contig,
                    "seed": int(seed),
                    "n_true_domains": n_true,
                    "n_pred_clusters": int(metrics["n_pred_clusters"]),
                    "single_cluster_warning": bool(metrics["single_cluster_warning"]),
                    "macro_f1": float(metrics["macro_f1"]),
                    "balanced_accuracy": float(metrics["balanced_accuracy"]),
                    "ari": float(metrics["ari"]),
                    "ami": float(metrics["ami"]),
                    "thin_domain_mean_f1": float(metrics["thin_domain_mean_f1"]),
                    "thin_domain_mean_iou": float(metrics["thin_domain_mean_iou"]),
                    "thin_domain_mean_recall": float(metrics["thin_domain_mean_recall"]),
                    "boundary_f1_hop0": float(metrics["boundary_f1_hop0"]),
                    "boundary_f1_hop1": float(metrics["boundary_f1_hop1"]),
                    "pas": metrics["pas"],
                    "silhouette_cosine": float(metrics["silhouette_cosine"]),
                    "mcr2_delta_r": float(metrics["mcr2_delta_r"]),
                    "frozen_ref_cross_boundary_ap": float(fdiag["frozen_ref_cross_boundary_ap"]),
                    "frozen_ref_cross_boundary_ap_null_mean": float(fdiag["frozen_ref_cross_boundary_ap_null_mean"]),
                    "frozen_ref_cross_boundary_ap_delta": float(fdiag["frozen_ref_cross_boundary_ap_delta"]),
                    "subspace_mean_cos2": float(fdiag["subspace_mean_cos2"]),
                    "subspace_leakage_1m_cos2": float(fdiag["subspace_leakage_1m_cos2"]),
                    "embed_wall_seconds": float(res["wall_seconds"]),
                    "peak_gpu_mb": float(res.get("peak_gpu_mb", 0.0)),
                    "peak_rss_mb": float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0),
                })
    print(f"DONE_SLICE {suite} {item['slice_id']}", flush=True)
    return rows, openloop_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--suite", choices=["cpu", "gpu"], required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 19, 29, 41, 53])
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[3]
    cfg = yaml.safe_load((repo_root / "data" / "configs" / "benchmark_protocol.yaml").read_text())
    thin_thr = float(cfg["metrics"]["thin_domain_fraction_threshold"])
    mcr2_eps2 = float(cfg["metrics"]["mcr2_eps2"])

    if args.suite == "cpu":
        methods = [
            "PCA",
            "LE_Expr",
            "LE_Coupled",
            "DiffusionMaps",
            "Spectral_Coupled",
            "GraphPCA",
            "BANKSY",
            "DenoiseRegraph_2Step",
            "AdaptiveSpectral_CLR",
        ]
    else:
        methods = ["STAGATE_GPU", "GraphST_GPU"]

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    h5ads = sorted(data_dir.glob("*.h5ad"))
    assert len(h5ads) > 0, f"No h5ad files found in {data_dir}"

    tasks = [(str(p), args.suite, methods, args.seeds, thin_thr, mcr2_eps2) for p in h5ads]
    rows: List[Dict[str, object]] = []
    openloop_rows: List[Dict[str, object]] = []

    if args.workers > 1 and args.suite == "cpu":
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            for r_list, d_list in pool.map(_process_one_slice, tasks):
                rows.extend(r_list)
                openloop_rows.extend(d_list)
    else:
        for t in tasks:
            r_list, d_list = _process_one_slice(t)
            rows.extend(r_list)
            openloop_rows.extend(d_list)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"phase1_{args.suite}_raw_metrics.tsv", sep="\t", index=False)
    if openloop_rows:
        pd.DataFrame(openloop_rows).to_csv(out_dir / "phase1_openloop_graph_diagnostics.tsv", sep="\t", index=False)
    print(json.dumps({"suite": args.suite, "n_rows": len(rows), "n_slices": len(h5ads)}, indent=2))


if __name__ == "__main__":
    main()
