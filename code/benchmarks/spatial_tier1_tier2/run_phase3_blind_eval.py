import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import resource
from pathlib import Path
from typing import Dict, List, Optional, Tuple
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
from eval.metrics import donor_paired_bootstrap, evaluate_prediction_bundle
from eval.phase1_diagnostics import compute_embedding_frozen_graph_diagnostics
from eval.stavag_verification import evaluate_stavag_heldout_boundaries
from realm.iterative_manifold import run_iterative_manifold
from realm.sparse_solver import build_symmetric_knn_affinity


def _run_spatial_method(method: str, X: np.ndarray, coords: np.ndarray, frozen_params: Dict[str, object], seed: int) -> Dict[str, object]:
    if method in ("A0_OpenLoop", "A1_EdgeOnly", "A2_MacroOnly", "A4_FullClosedLoop"):
        return run_iterative_manifold(
            X,
            coords,
            variant=method,
            compute_commutator=(seed == 11 and method in ("A0_OpenLoop", "A4_FullClosedLoop")),
            seed=seed,
            **frozen_params,
        )
    if method == "GraphPCA":
        return run_graphpca(X, coords, lam=2.0, d=20, seed=seed)
    if method == "BANKSY":
        return run_banksy(X, coords, lam_m=0.8, d=20, seed=seed)
    if method == "Spectral_Coupled":
        return run_spectral_clustering_embedding(X, coords, d=20, seed=seed)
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
    raise ValueError(f"Unknown spatial method: {method}")


def _run_scrna_method(method: str, X: np.ndarray, frozen_params: Dict[str, object], seed: int) -> Dict[str, object]:
    if method in ("A0_OpenLoop", "A1_EdgeOnly", "A2_MacroOnly", "A4_FullClosedLoop"):
        p = dict(frozen_params)
        p["omega"] = 0.0
        return run_iterative_manifold(X, None, variant=method, compute_commutator=False, seed=seed, **p)
    if method == "PCA":
        return run_pca_baseline(X, d=20, seed=seed)
    if method == "LE_Expr":
        return run_laplacian_eigenmaps(X, None, coupled=False, d=20, seed=seed)
    if method == "DiffusionMaps":
        return run_diffusion_maps(X, None, d=20, seed=seed)
    if method == "AdaptiveSpectral_CLR":
        return run_adaptive_spectral_clr(X, None, d=20, n_iters=5, seed=seed)
    raise ValueError(f"Unknown scRNA method: {method}")


def _eval_one_spatial_slice(
    task: Tuple[str, List[str], Dict[str, object], List[int], float, float, str]
) -> List[Dict[str, object]]:
    h5_str, methods, frozen_params, seeds, thin_thr, mcr2_eps2, suite = task
    adata = ad.read_h5ad(h5_str)
    hv = np.asarray(adata.var["highly_variable"].values, dtype=bool)
    X_sub = adata.X[:, hv]
    X = X_sub.toarray().astype(np.float64) if sparse.issparse(X_sub) else np.asarray(X_sub, dtype=np.float64)

    has_stavag = "stavag_heldout" in adata.var.columns
    if has_stavag:
        st_mask = np.asarray(adata.var["stavag_heldout"].values, dtype=bool)
        assert not np.any(hv & st_mask), "STAVAG held-out genes must be strictly disjoint from modeling HVGs"
        X_st_sub = adata.X[:, st_mask]
        X_st = X_st_sub.toarray().astype(np.float64) if sparse.issparse(X_st_sub) else np.asarray(X_st_sub, dtype=np.float64)
    else:
        X_st = None

    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    y_true = np.asarray(adata.obs["domain"].astype(str).values)
    n_true = int(len(np.unique(y_true)))
    ref_adj = build_symmetric_knn_affinity(coords, k=6)
    contig = bool(adata.uns.get("contiguous_domains", False))
    dataset = str(adata.obs["dataset"].iloc[0])
    donor_id = str(adata.obs["donor_id"].iloc[0])
    slice_id = str(adata.obs["slice_id"].iloc[0])
    tier = str(adata.obs["tier"].iloc[0])

    rows: List[Dict[str, object]] = []
    for method in methods:
        for seed in seeds:
            res = _run_spatial_method(method, X, coords, frozen_params, seed=seed)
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
                st_metrics = (
                    evaluate_stavag_heldout_boundaries(X_st, y_pred, ref_adj)
                    if X_st is not None
                    else {
                        "stavag_boundary_contrast": float("nan"),
                        "stavag_boundary_auroc": float("nan"),
                        "stavag_variance_r2": float("nan"),
                        "stavag_n_genes": 0,
                    }
                )
                rows.append({
                    "suite": suite,
                    "tier": tier,
                    "dataset": dataset,
                    "donor_id": donor_id,
                    "slice_id": slice_id,
                    "method": method,
                    "clustering_head": head_mode,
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
                    "boundary_f1_hop0": float(metrics["boundary_f1_hop0"]),
                    "boundary_f1_hop1": float(metrics["boundary_f1_hop1"]),
                    "frozen_ref_cross_boundary_ap_delta": float(fdiag["frozen_ref_cross_boundary_ap_delta"]),
                    "subspace_leakage_1m_cos2": float(fdiag["subspace_leakage_1m_cos2"]),
                    "stavag_boundary_contrast": float(st_metrics["stavag_boundary_contrast"]),
                    "stavag_boundary_auroc": float(st_metrics["stavag_boundary_auroc"]),
                    "stavag_variance_r2": float(st_metrics["stavag_variance_r2"]),
                    "stavag_n_genes": int(st_metrics["stavag_n_genes"]),
                    "energy_monotone": res.get("energy_monotone", True),
                    "n_components_final": res.get("n_components_final", 1),
                    "kappa_full": float(res.get("kappa_final", float("nan"))),
                    "kappa_subspace": float(res.get("kappa_subspace", float("nan"))),
                    "total_cg_iters": int(res.get("total_cg_iters", 0)),
                    "embed_wall_seconds": float(res["wall_seconds"]),
                    "peak_gpu_mb": float(res.get("peak_gpu_mb", 0.0)),
                    "peak_rss_mb": float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0),
                })
    print(f"DONE_PHASE3_SPATIAL {suite} {tier} {slice_id}", flush=True)
    return rows


def _eval_scrna(
    h5_path: Path,
    frozen_params: Dict[str, object],
    seeds: List[int],
    thin_thr: float,
    mcr2_eps2: float,
) -> List[Dict[str, object]]:
    adata = ad.read_h5ad(h5_path)
    hv = np.asarray(adata.var["highly_variable"].values, dtype=bool)
    X_sub = adata.X[:, hv]
    X = X_sub.toarray().astype(np.float64) if sparse.issparse(X_sub) else np.asarray(X_sub, dtype=np.float64)
    y_true = np.asarray(adata.obs["domain"].astype(str).values)
    n_true = int(len(np.unique(y_true)))
    dataset = str(adata.obs["dataset"].iloc[0])
    donor_id = str(adata.obs["donor_id"].iloc[0])
    slice_id = str(adata.obs["slice_id"].iloc[0])

    methods = [
        "PCA",
        "LE_Expr",
        "DiffusionMaps",
        "AdaptiveSpectral_CLR",
        "A0_OpenLoop",
        "A1_EdgeOnly",
        "A2_MacroOnly",
        "A4_FullClosedLoop",
    ]
    rows: List[Dict[str, object]] = []
    for method in methods:
        for seed in seeds:
            res = _run_scrna_method(method, X, frozen_params, seed=seed)
            Z = res["Z"]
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
                    ref_adj=None,
                    contiguous_domains=False,
                    thin_fraction_threshold=thin_thr,
                    mcr2_eps2=mcr2_eps2,
                    seed=seed,
                )
                rows.append({
                    "tier": "tier3_scrna",
                    "dataset": dataset,
                    "donor_id": donor_id,
                    "slice_id": slice_id,
                    "method": method,
                    "clustering_head": head_mode,
                    "seed": int(seed),
                    "n_true_domains": n_true,
                    "n_pred_clusters": int(metrics["n_pred_clusters"]),
                    "macro_f1": float(metrics["macro_f1"]),
                    "balanced_accuracy": float(metrics["balanced_accuracy"]),
                    "ari": float(metrics["ari"]),
                    "ami": float(metrics["ami"]),
                    "thin_domain_mean_f1": float(metrics["thin_domain_mean_f1"]),
                    "silhouette_cosine": float(metrics["silhouette_cosine"]),
                    "mcr2_delta_r": float(metrics["mcr2_delta_r"]),
                    "energy_monotone": res.get("energy_monotone", True),
                    "n_components_final": res.get("n_components_final", 1),
                    "total_cg_iters": int(res.get("total_cg_iters", 0)),
                    "embed_wall_seconds": float(res["wall_seconds"]),
                })
    print(f"DONE_PHASE3_SCRNA {slice_id}", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier2-dir", required=True)
    parser.add_argument("--tier1-dir", default="")
    parser.add_argument("--scrna-h5ad", default="")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--suite", choices=["cpu", "gpu"], required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 19, 29, 41, 53])
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[3]
    cfg = yaml.safe_load((repo_root / "data" / "configs" / "benchmark_protocol.yaml").read_text())
    frozen = yaml.safe_load((repo_root / "data" / "configs" / "frozen_phase2_params.yaml").read_text())
    frozen_params = dict(frozen["parameters"])
    thin_thr = float(cfg["metrics"]["thin_domain_fraction_threshold"])
    mcr2_eps2 = float(cfg["metrics"]["mcr2_eps2"])

    if args.suite == "cpu":
        methods = [
            "A0_OpenLoop",
            "A1_EdgeOnly",
            "A2_MacroOnly",
            "A4_FullClosedLoop",
            "GraphPCA",
            "BANKSY",
            "Spectral_Coupled",
            "DenoiseRegraph_2Step",
            "AdaptiveSpectral_CLR",
        ]
    else:
        methods = ["STAGATE_GPU", "GraphST_GPU"]

    spatial_paths = sorted(Path(args.tier2_dir).glob("*.h5ad"))
    if args.tier1_dir:
        t1_real = sorted([p for p in Path(args.tier1_dir).glob("*.h5ad") if ("hbrc1" in p.name or "maynard" in p.name)])
        spatial_paths = t1_real + spatial_paths

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(str(p), methods, frozen_params, args.seeds, thin_thr, mcr2_eps2, args.suite) for p in spatial_paths]
    rows: List[Dict[str, object]] = []
    if args.workers > 1 and args.suite == "cpu":
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            for r_list in pool.map(_eval_one_spatial_slice, tasks):
                rows.extend(r_list)
    else:
        for t in tasks:
            rows.extend(_eval_one_spatial_slice(t))

    df_sp = pd.DataFrame(rows)
    df_sp.to_csv(out_dir / f"phase3_spatial_{args.suite}_raw.tsv", sep="\t", index=False)

    if args.suite == "cpu" and args.scrna_h5ad:
        sc_rows = _eval_scrna(Path(args.scrna_h5ad), frozen_params, args.seeds, thin_thr, mcr2_eps2)
        df_sc = pd.DataFrame(sc_rows)
        df_sc.to_csv(out_dir / "phase3_scrna_raw.tsv", sep="\t", index=False)
        sc_sum = df_sc.groupby(["clustering_head", "method"], as_index=False)[
            ["macro_f1", "balanced_accuracy", "ari", "ami", "thin_domain_mean_f1", "n_pred_clusters", "energy_monotone", "embed_wall_seconds"]
        ].mean()
        sc_sum.to_csv(out_dir / "phase3_scrna_summary.tsv", sep="\t", index=False)
        print("\n=== TIER 3 LOCKED scRNA (paul15, omega=0) ===")
        print(sc_sum.sort_values(["clustering_head", "macro_f1"], ascending=[True, False]).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(json.dumps({"suite": args.suite, "n_spatial_rows": len(rows), "n_slices": len(spatial_paths)}, indent=2))


if __name__ == "__main__":
    main()
