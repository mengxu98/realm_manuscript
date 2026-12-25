import argparse
from concurrent.futures import ProcessPoolExecutor
import resource
from pathlib import Path
from typing import Dict, List, Tuple
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
import yaml

from eval.clustering_heads import cluster_embedding
from eval.metrics import donor_paired_bootstrap, evaluate_prediction_bundle
from eval.phase1_diagnostics import compute_embedding_frozen_graph_diagnostics
from realm.iterative_manifold import run_iterative_manifold
from realm.sparse_solver import build_symmetric_knn_affinity


def _load_slice(path: Path) -> Dict[str, object]:
    adata = ad.read_h5ad(path)
    hv = np.asarray(adata.var["highly_variable"].values, dtype=bool)
    X_sub = adata.X[:, hv]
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


def _run_slice_ablation(
    task: Tuple[str, List[str], List[int], float, float]
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    h5_str, variants, seeds, thin_thr, mcr2_eps2 = task
    item = _load_slice(Path(h5_str))
    X = item["X"]
    coords = item["coords"]
    y_true = item["y_true"]
    n_true = int(len(np.unique(y_true)))
    ref_adj = build_symmetric_knn_affinity(coords, k=6)
    contig = bool(item["contiguous_domains"])

    rows: List[Dict[str, object]] = []
    traj_rows: List[Dict[str, object]] = []

    for var in variants:
        for seed in seeds:
            out = run_iterative_manifold(
                X,
                coords,
                variant=var,
                d=20,
                k_spat=6,
                k_expr=15,
                omega=0.6,
                lam=3.5,
                gamma=0.08,
                beta=0.5,
                tilde_eta_s=3.0,
                tilde_eta_e=1.5,
                tilde_tau=0.5,
                macro_resolution=1.5,
                subspace_rank=3,
                max_iters=8,
                compute_commutator=(seed == seeds[0] and var in ("A0_OpenLoop", "A1_EdgeOnly", "A4_PrototypeMacro", "A4_FullClosedLoop")),
                seed=seed,
            )
            Z = out["Z"]
            fdiag = compute_embedding_frozen_graph_diagnostics(Z, y_true, ref_adj, n_null=100, seed=seed)
            if seed == seeds[0]:
                for t_rec in out["trajectory"]:
                    traj_rows.append({
                        "dataset": item["dataset"],
                        "donor_id": item["donor_id"],
                        "slice_id": item["slice_id"],
                        "variant": var,
                        "seed": int(seed),
                        **t_rec,
                    })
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
                    "method": var,
                    "clustering_head": head_mode,
                    "dataset": item["dataset"],
                    "donor_id": item["donor_id"],
                    "slice_id": item["slice_id"],
                    "tier": item["tier"],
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
                    "boundary_f1_hop0": float(metrics["boundary_f1_hop0"]),
                    "boundary_f1_hop1": float(metrics["boundary_f1_hop1"]),
                    "pas": metrics["pas"],
                    "silhouette_cosine": float(metrics["silhouette_cosine"]),
                    "mcr2_delta_r": float(metrics["mcr2_delta_r"]),
                    "frozen_ref_cross_boundary_ap": float(fdiag["frozen_ref_cross_boundary_ap"]),
                    "frozen_ref_cross_boundary_ap_delta": float(fdiag["frozen_ref_cross_boundary_ap_delta"]),
                    "subspace_mean_cos2": float(fdiag["subspace_mean_cos2"]),
                    "subspace_leakage_1m_cos2": float(fdiag["subspace_leakage_1m_cos2"]),
                    "n_iters_run": int(out["n_iters_run"]),
                    "energy_init": float(out["energy_init"]),
                    "energy_final": float(out["energy_final"]),
                    "energy_monotone": bool(out["energy_monotone"]),
                    "n_components_init": int(out["n_components_init"]),
                    "n_components_final": int(out["n_components_final"]),
                    "min_pos_eigenvalue": float(out["min_pos_eigenvalue"]),
                    "kappa_final": float(out["kappa_final"]),
                    "embed_wall_seconds": float(out["wall_seconds"]),
                    "peak_rss_mb": float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0),
                })
    print(f"DONE_PHASE2 {item['slice_id']}", flush=True)
    return rows, traj_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev-dir", required=True)
    parser.add_argument("--ctrl-dir", required=True)
    parser.add_argument("--phase1-all-tsv", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 19, 29, 41, 53])
    parser.add_argument("--variants", nargs="+", default=None)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[3]
    cfg = yaml.safe_load((repo_root / "data" / "configs" / "benchmark_protocol.yaml").read_text())
    thin_thr = float(cfg["metrics"]["thin_domain_fraction_threshold"])
    mcr2_eps2 = float(cfg["metrics"]["mcr2_eps2"])

    variants = args.variants or [
        "A0_OpenLoop",
        "A1_EdgeOnly",
        "A2_MacroOnly",
        "A3_HardPruneNoDamp",
        "A4_PrototypeMacro",
        "A4_FullClosedLoop",
    ]
    dev_paths = sorted(Path(args.dev_dir).glob("*.h5ad"))
    ctrl_paths = sorted(Path(args.ctrl_dir).glob("synthetic_syn_clean_*.h5ad")) if Path(args.ctrl_dir).is_dir() else []
    all_paths = dev_paths + ctrl_paths
    assert len(dev_paths) > 0, f"No dev .h5ad files found in {args.dev_dir}"
    tasks = [(str(p), variants, args.seeds, thin_thr, mcr2_eps2) for p in all_paths]

    rows: List[Dict[str, object]] = []
    traj_rows: List[Dict[str, object]] = []
    if args.workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            for r_list, t_list in pool.map(_run_slice_ablation, tasks):
                rows.extend(r_list)
                traj_rows.extend(t_list)
    else:
        for t in tasks:
            r_list, t_list = _run_slice_ablation(t)
            rows.extend(r_list)
            traj_rows.extend(t_list)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "phase2_ablation_raw.tsv", sep="\t", index=False)
    pd.DataFrame(traj_rows).to_csv(out_dir / "phase2_trajectories.tsv", sep="\t", index=False)

    df_dev = df[df["tier"] == "tier1_dev"].copy()
    df_ctrl = df[df["tier"] != "tier1_dev"].copy()
    metric_cols = [
        "macro_f1",
        "balanced_accuracy",
        "ari",
        "ami",
        "thin_domain_mean_f1",
        "boundary_f1_hop1",
        "frozen_ref_cross_boundary_ap_delta",
        "subspace_leakage_1m_cos2",
        "n_pred_clusters",
        "n_iters_run",
        "n_components_final",
        "min_pos_eigenvalue",
        "embed_wall_seconds",
    ]
    dev_slice = df_dev.groupby(["clustering_head", "dataset", "donor_id", "slice_id", "method"], as_index=False)[metric_cols].mean()
    dev_ds = dev_slice.groupby(["clustering_head", "dataset", "method"], as_index=False)[metric_cols].mean()
    dev_ds.to_csv(out_dir / "phase2_dev_dataset_summary.tsv", sep="\t", index=False)

    ctrl_ds = df_ctrl.groupby(["clustering_head", "method"], as_index=False)[metric_cols].mean()
    ctrl_ds.to_csv(out_dir / "phase2_noregression_summary.tsv", sep="\t", index=False)

    p1 = pd.read_csv(args.phase1_all_tsv, sep="\t")
    p1_slice = p1.groupby(["clustering_head", "dataset", "donor_id", "slice_id", "method"], as_index=False)[
        ["macro_f1", "ari", "thin_domain_mean_f1", "boundary_f1_hop1", "frozen_ref_cross_boundary_ap_delta", "subspace_leakage_1m_cos2", "embed_wall_seconds"]
    ].mean()
    p2_slice = df_dev.groupby(["clustering_head", "dataset", "donor_id", "slice_id", "method"], as_index=False)[
        ["macro_f1", "ari", "thin_domain_mean_f1", "boundary_f1_hop1", "frozen_ref_cross_boundary_ap_delta", "subspace_leakage_1m_cos2", "embed_wall_seconds"]
    ].mean()
    combined_real = pd.concat([p1_slice, p2_slice], ignore_index=True)
    combined_real = combined_real[combined_real["dataset"].isin(["hbrc1_visium", "maynard_dlpfc"])]

    boot_rows = []
    for head in ("leiden_estimated_k", "gmm_oracle_k"):
        sub_h = combined_real[combined_real["clustering_head"] == head]
        for cand in ("A4_FullClosedLoop", "A4_PrototypeMacro"):
            a_df = sub_h[sub_h["method"] == cand].set_index("slice_id")
            if len(a_df) == 0:
                continue
            for comp in ("A0_OpenLoop", "A1_EdgeOnly", "A2_MacroOnly", "A3_HardPruneNoDamp", "GraphPCA", "BANKSY", "AdaptiveSpectral_CLR", "STAGATE_GPU", "GraphST_GPU"):
                b_df = sub_h[sub_h["method"] == comp].set_index("slice_id")
                common = a_df.index.intersection(b_df.index)
                if len(common) == 0:
                    continue
                for metric in ("macro_f1", "ari", "thin_domain_mean_f1", "boundary_f1_hop1"):
                    res_b = donor_paired_bootstrap(
                        a_df.loc[common, metric].values,
                        b_df.loc[common, metric].values,
                        a_df.loc[common, "donor_id"].values,
                        n_boot=2000,
                        seed=11,
                    )
                    slice_delta = float(np.mean(a_df.loc[common, metric].values - b_df.loc[common, metric].values))
                    boot_rows.append({
                        "clustering_head": head,
                        "candidate": cand,
                        "comparator": comp,
                        "metric": metric,
                        "n_slices": int(len(common)),
                        "slice_mean_delta": slice_delta,
                        **res_b,
                    })
    pd.DataFrame(boot_rows).to_csv(out_dir / "phase2_real_dev_paired_comparison.tsv", sep="\t", index=False)

    for head in ("leiden_estimated_k", "gmm_oracle_k"):
        print(f"\n=== PHASE 2 DEV ABLATION ({head}) ===")
        sub = dev_ds[dev_ds["clustering_head"] == head][
            ["dataset", "method", "macro_f1", "ari", "thin_domain_mean_f1", "boundary_f1_hop1", "frozen_ref_cross_boundary_ap_delta", "n_pred_clusters", "n_components_final", "embed_wall_seconds"]
        ].sort_values(["dataset", "macro_f1"], ascending=[True, False])
        print(sub.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== NO-REGRESSION CONTROL SUMMARY ===")
    print(ctrl_ds[["clustering_head", "method", "macro_f1", "ari", "n_components_final"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    health = df_dev.groupby("method", as_index=False)[["energy_monotone", "n_components_init", "n_components_final", "min_pos_eigenvalue", "kappa_final"]].mean()
    print("\n=== CONVERGENCE & STRUCTURAL HEALTH ===")
    print(health.to_string(index=False, float_format=lambda x: f"{x:.5f}"))


if __name__ == "__main__":
    main()
