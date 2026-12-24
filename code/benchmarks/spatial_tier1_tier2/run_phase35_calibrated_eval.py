import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple
import anndata as ad
import leidenalg
import numpy as np
import pandas as pd
from scipy import sparse
import yaml

from eval.clustering_heads import _build_igraph_from_embedding, cluster_embedding
from eval.metrics import compute_classification_metrics, evaluate_prediction_bundle
from eval.stavag_verification import evaluate_stavag_heldout_boundaries
from realm.iterative_manifold import run_iterative_manifold
from realm.sparse_solver import build_symmetric_knn_affinity


def _eval_cal_slice(
    task: Tuple[str, Dict[str, object], List[int], float, float, List[float], str, str]
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    h5_str, params, seeds, thin_thr, mcr2_eps2, res_grid, variant, method_label = task
    adata = ad.read_h5ad(h5_str)
    hv = np.asarray(adata.var["highly_variable"].values, dtype=bool)
    X_sub = adata.X[:, hv]
    X = X_sub.toarray().astype(np.float64) if sparse.issparse(X_sub) else np.asarray(X_sub, dtype=np.float64)

    has_stavag = "stavag_heldout" in adata.var.columns
    if has_stavag:
        st_mask = np.asarray(adata.var["stavag_heldout"].values, dtype=bool)
        assert not np.any(hv & st_mask)
        X_st_sub = adata.X[:, st_mask]
        X_st = X_st_sub.toarray().astype(np.float64) if sparse.issparse(X_st_sub) else np.asarray(X_st_sub, dtype=np.float64)
    else:
        X_st = None

    has_coords = "spatial" in adata.obsm
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64) if has_coords else None
    y_true = np.asarray(adata.obs["domain"].astype(str).values)
    n_true = int(len(np.unique(y_true)))
    ref_adj = build_symmetric_knn_affinity(coords, k=6) if coords is not None else None
    contig = bool(adata.uns.get("contiguous_domains", False))
    dataset = str(adata.obs["dataset"].iloc[0])
    donor_id = str(adata.obs["donor_id"].iloc[0])
    slice_id = str(adata.obs["slice_id"].iloc[0])
    tier = str(adata.obs["tier"].iloc[0])

    run_p = dict(params)
    if coords is None:
        run_p["omega"] = 0.0

    head_rows: List[Dict[str, object]] = []
    sweep_rows: List[Dict[str, object]] = []
    for seed in seeds:
        out = run_iterative_manifold(
            X,
            coords,
            variant=variant,
            compute_commutator=False,
            seed=seed,
            **run_p,
        )
        Z = out["Z"]
        for head_mode in ("leiden_estimated_k", "leiden_matched_k", "kmeans_oracle_k", "gmm_oracle_k"):
            y_pred, head_info = cluster_embedding(
                Z,
                mode=head_mode,
                n_clusters=n_true if head_mode != "leiden_estimated_k" else None,
                seed=seed,
            )
            m = evaluate_prediction_bundle(
                y_true,
                y_pred,
                Z,
                ref_adj=ref_adj,
                contiguous_domains=contig,
                thin_fraction_threshold=thin_thr,
                mcr2_eps2=mcr2_eps2,
                seed=seed,
            )
            st = (
                evaluate_stavag_heldout_boundaries(X_st, y_pred, ref_adj)
                if (X_st is not None and ref_adj is not None)
                else {
                    "stavag_boundary_contrast": float("nan"),
                    "stavag_boundary_auroc": float("nan"),
                    "stavag_variance_r2": float("nan"),
                    "stavag_adj_r2": float("nan"),
                }
            )
            head_rows.append({
                "tier": tier,
                "dataset": dataset,
                "donor_id": donor_id,
                "slice_id": slice_id,
                "method": method_label,
                "clustering_head": head_mode,
                "seed": int(seed),
                "n_true_domains": n_true,
                "n_pred_clusters": int(m["n_pred_clusters"]),
                "k_abs_error": int(abs(int(m["n_pred_clusters"]) - n_true)),
                "macro_f1": float(m["macro_f1"]),
                "micro_f1": float(m["micro_f1"]),
                "balanced_accuracy": float(m["balanced_accuracy"]),
                "ari": float(m["ari"]),
                "ami": float(m["ami"]),
                "nmi": float(m["nmi"]),
                "thin_domain_mean_f1": float(m["thin_domain_mean_f1"]),
                "boundary_f1_hop1": float(m.get("boundary_f1_hop1", float("nan"))),
                "stavag_boundary_contrast": float(st["stavag_boundary_contrast"]),
                "stavag_boundary_auroc": float(st["stavag_boundary_auroc"]),
                "stavag_variance_r2": float(st["stavag_variance_r2"]),
                "stavag_adj_r2": float(st["stavag_adj_r2"]),
                "energy_monotone": bool(out["energy_monotone"]),
                "n_components_final": int(out["n_components_final"]),
                "wall_seconds": float(out["wall_seconds"]),
                "selected_resolution": float(head_info.get("selected_resolution", float("nan"))),
            })

        if seed == seeds[0] and coords is not None:
            g_emb = _build_igraph_from_embedding(Z, n_neighbors=15)
            for r_val in res_grid:
                part = leidenalg.find_partition(
                    g_emb,
                    leidenalg.RBConfigurationVertexPartition,
                    weights="weight",
                    resolution_parameter=float(r_val),
                    seed=int(seed),
                )
                yp = np.asarray(part.membership, dtype=np.int64)
                cm = compute_classification_metrics(y_true, yp, thin_fraction_threshold=thin_thr)
                sweep_rows.append({
                    "tier": tier,
                    "dataset": dataset,
                    "donor_id": donor_id,
                    "slice_id": slice_id,
                    "method": method_label,
                    "resolution": float(r_val),
                    "n_true_domains": n_true,
                    "n_pred_clusters": int(cm["n_pred_clusters"]),
                    "macro_f1": float(cm["macro_f1"]),
                    "micro_f1": float(cm["micro_f1"]),
                    "ari": float(cm["ari"]),
                    "ami": float(cm["ami"]),
                    "nmi": float(cm["nmi"]),
                })
    print(f"DONE_CAL {dataset} {slice_id}", flush=True)
    return head_rows, sweep_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--variant", default="A4_FullClosedLoop")
    parser.add_argument("--method-label", default="A4_Calibrated")
    parser.add_argument("--prefix", default="a4_calibrated")
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 19, 29, 41, 53])
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[3]
    cfg = yaml.safe_load((repo_root / "data" / "configs" / "benchmark_protocol.yaml").read_text())
    cal = yaml.safe_load((repo_root / "data" / "configs" / "frozen_phase35_calibrated.yaml").read_text())
    params = dict(cal["parameters"])
    thin_thr = float(cfg["metrics"]["thin_domain_fraction_threshold"])
    mcr2_eps2 = float(cfg["metrics"]["mcr2_eps2"])
    res_grid = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.6, 2.0]

    root = Path(args.processed_root)
    paths = (
        [root / "tier1_dev" / "hbrc1_visium_blockA_sec1.h5ad"]
        + sorted((root / "tier1_dev").glob("maynard_dlpfc_*.h5ad"))
        + sorted((root / "tier2_heldout_validation").glob("maynard_dlpfc_*.h5ad"))
        + sorted((root / "tier2_ext_her2st").glob("her2st_*.h5ad"))
        + sorted((root / "tier3_locked_test_and_controls").glob("*.h5ad"))
    )

    tasks = [(str(p), params, args.seeds, thin_thr, mcr2_eps2, res_grid, args.variant, args.method_label) for p in paths]
    head_rows: List[Dict[str, object]] = []
    sweep_rows: List[Dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        for h_r, s_r in pool.map(_eval_cal_slice, tasks):
            head_rows.extend(h_r)
            sweep_rows.extend(s_r)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df_h = pd.DataFrame(head_rows)
    df_s = pd.DataFrame(sweep_rows)
    df_h.to_csv(out_dir / f"{args.prefix}_all_raw.tsv", sep="\t", index=False)
    df_s.to_csv(out_dir / f"{args.prefix}_leiden_sweep.tsv", sep="\t", index=False)

    mcols = [
        "macro_f1",
        "micro_f1",
        "balanced_accuracy",
        "ari",
        "ami",
        "nmi",
        "thin_domain_mean_f1",
        "boundary_f1_hop1",
        "n_pred_clusters",
        "k_abs_error",
        "stavag_boundary_contrast",
        "stavag_boundary_auroc",
        "stavag_adj_r2",
        "energy_monotone",
        "n_components_final",
    ]
    sl_df = df_h.groupby(["tier", "dataset", "clustering_head", "donor_id", "slice_id", "method"], as_index=False)[mcols].mean()
    dn_df = sl_df.groupby(["tier", "dataset", "clustering_head", "donor_id", "method"], as_index=False)[mcols].mean()
    ds_df = dn_df.groupby(["tier", "dataset", "clustering_head", "method"], as_index=False)[mcols].mean()

    dn_df.to_csv(out_dir / f"{args.prefix}_by_donor.tsv", sep="\t", index=False)
    ds_df.to_csv(out_dir / f"{args.prefix}_by_dataset.tsv", sep="\t", index=False)

    print(f"=== {args.method_label} SUMMARY BY DATASET & HEAD ===")
    print(
        ds_df[
            ["tier", "dataset", "clustering_head", "macro_f1", "micro_f1", "ari", "nmi", "n_pred_clusters", "stavag_boundary_contrast", "stavag_adj_r2", "energy_monotone"]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )


if __name__ == "__main__":
    main()
