import argparse
from concurrent.futures import ProcessPoolExecutor
import json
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
from spatial_tier1_tier2.run_phase3_blind_eval import _run_scrna_method, _run_spatial_method
from realm.sparse_solver import build_symmetric_knn_affinity


def _eval_slice_deconfound(
    task: Tuple[str, List[str], Dict[str, object], List[int], float, float, List[float]]
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    h5_str, methods, frozen_params, seeds, thin_thr, mcr2_eps2, res_grid = task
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

    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    y_true = np.asarray(adata.obs["domain"].astype(str).values)
    n_true = int(len(np.unique(y_true)))
    ref_adj = build_symmetric_knn_affinity(coords, k=6)
    contig = bool(adata.uns.get("contiguous_domains", False))
    dataset = str(adata.obs["dataset"].iloc[0])
    donor_id = str(adata.obs["donor_id"].iloc[0])
    slice_id = str(adata.obs["slice_id"].iloc[0])
    tier = str(adata.obs["tier"].iloc[0])

    head_rows: List[Dict[str, object]] = []
    sweep_rows: List[Dict[str, object]] = []

    for method in methods:
        for seed in seeds:
            res = _run_spatial_method(method, X, coords, frozen_params, seed=seed)
            Z = res["Z"]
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
                    if X_st is not None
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
                    "method": method,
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
                    "boundary_f1_hop1": float(m["boundary_f1_hop1"]),
                    "stavag_boundary_contrast": float(st["stavag_boundary_contrast"]),
                    "stavag_boundary_auroc": float(st["stavag_boundary_auroc"]),
                    "stavag_variance_r2": float(st["stavag_variance_r2"]),
                    "stavag_adj_r2": float(st["stavag_adj_r2"]),
                    "selected_resolution": float(head_info.get("selected_resolution", float("nan"))),
                })

            if seed == seeds[0]:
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
                        "method": method,
                        "resolution": float(r_val),
                        "n_true_domains": n_true,
                        "n_pred_clusters": int(cm["n_pred_clusters"]),
                        "macro_f1": float(cm["macro_f1"]),
                        "micro_f1": float(cm["micro_f1"]),
                        "ari": float(cm["ari"]),
                        "ami": float(cm["ami"]),
                        "nmi": float(cm["nmi"]),
                    })
    print(f"DONE_DECONFOUND {tier} {slice_id}", flush=True)
    return head_rows, sweep_rows


def _eval_scrna_deconfound(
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
            for head_mode in ("leiden_estimated_k", "leiden_matched_k", "kmeans_oracle_k", "gmm_oracle_k"):
                y_pred, _ = cluster_embedding(
                    Z,
                    mode=head_mode,
                    n_clusters=n_true if head_mode != "leiden_estimated_k" else None,
                    seed=seed,
                )
                m = evaluate_prediction_bundle(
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
                    "method": method,
                    "clustering_head": head_mode,
                    "seed": int(seed),
                    "n_true_domains": n_true,
                    "n_pred_clusters": int(m["n_pred_clusters"]),
                    "k_abs_error": int(abs(int(m["n_pred_clusters"]) - n_true)),
                    "macro_f1": float(m["macro_f1"]),
                    "micro_f1": float(m["micro_f1"]),
                    "ari": float(m["ari"]),
                    "ami": float(m["ami"]),
                    "nmi": float(m["nmi"]),
                    "thin_domain_mean_f1": float(m["thin_domain_mean_f1"]),
                })
    print("DONE_DECONFOUND_SCRNA paul15", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier1-dir", required=True)
    parser.add_argument("--tier2-dir", required=True)
    parser.add_argument("--scrna-h5ad", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 19, 29, 41, 53])
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[3]
    cfg = yaml.safe_load((repo_root / "data" / "configs" / "benchmark_protocol.yaml").read_text())
    frozen = yaml.safe_load((repo_root / "data" / "configs" / "frozen_phase2_params.yaml").read_text())
    frozen_params = dict(frozen["parameters"])
    thin_thr = float(cfg["metrics"]["thin_domain_fraction_threshold"])
    mcr2_eps2 = float(cfg["metrics"]["mcr2_eps2"])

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
    res_grid = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.6, 2.0]
    t1_real = sorted([p for p in Path(args.tier1_dir).glob("*.h5ad") if ("hbrc1" in p.name or "maynard" in p.name)])
    t2_all = sorted(Path(args.tier2_dir).glob("*.h5ad"))
    all_paths = t1_real + t2_all

    tasks = [(str(p), methods, frozen_params, args.seeds, thin_thr, mcr2_eps2, res_grid) for p in all_paths]
    head_rows: List[Dict[str, object]] = []
    sweep_rows: List[Dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        for h_r, s_r in pool.map(_eval_slice_deconfound, tasks):
            head_rows.extend(h_r)
            sweep_rows.extend(s_r)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df_h = pd.DataFrame(head_rows)
    df_s = pd.DataFrame(sweep_rows)
    df_h.to_csv(out_dir / "phase35_deconfound_spatial_raw.tsv", sep="\t", index=False)
    df_s.to_csv(out_dir / "phase35_leiden_res_sweep.tsv", sep="\t", index=False)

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
    ]
    sl_df = df_h.groupby(["tier", "clustering_head", "dataset", "donor_id", "slice_id", "method"], as_index=False)[mcols].mean()
    dn_df = sl_df.groupby(["tier", "clustering_head", "dataset", "donor_id", "method"], as_index=False)[mcols].mean()
    t1_sum = dn_df[dn_df["tier"] == "tier1_dev"].groupby(["clustering_head", "method"], as_index=False)[mcols].mean()
    t2_sum = dn_df[dn_df["tier"] == "tier2_heldout_validation"].groupby(["clustering_head", "method"], as_index=False)[mcols].mean()
    all4_sum = dn_df.groupby(["clustering_head", "method"], as_index=False)[mcols].mean()

    dn_df.to_csv(out_dir / "phase35_deconfound_by_donor.tsv", sep="\t", index=False)
    t1_sum.to_csv(out_dir / "phase35_deconfound_tier1_donor_equal.tsv", sep="\t", index=False)
    t2_sum.to_csv(out_dir / "phase35_deconfound_tier2_donor_equal.tsv", sep="\t", index=False)
    all4_sum.to_csv(out_dir / "phase35_deconfound_all4_donor_equal.tsv", sep="\t", index=False)

    sc_rows = _eval_scrna_deconfound(Path(args.scrna_h5ad), frozen_params, args.seeds, thin_thr, mcr2_eps2)
    df_sc = pd.DataFrame(sc_rows)
    df_sc.to_csv(out_dir / "phase35_deconfound_scrna_raw.tsv", sep="\t", index=False)
    sc_sum = df_sc.groupby(["clustering_head", "method"], as_index=False)[
        ["macro_f1", "micro_f1", "ari", "ami", "nmi", "thin_domain_mean_f1", "n_pred_clusters", "k_abs_error"]
    ].mean()
    sc_sum.to_csv(out_dir / "phase35_deconfound_scrna_summary.tsv", sep="\t", index=False)

    for label, tab in [("TIER 1 DEV (HBRC1+Br5292)", t1_sum), ("TIER 2 HELDOUT (Br5595+Br8100)", t2_sum), ("ALL 4 REAL DONORS", all4_sum)]:
        for hd in ("leiden_matched_k", "kmeans_oracle_k", "gmm_oracle_k", "leiden_estimated_k"):
            print(f"\n=== {label} | {hd} ===")
            sub = tab[tab["clustering_head"] == hd][
                ["method", "macro_f1", "micro_f1", "ari", "nmi", "thin_domain_mean_f1", "n_pred_clusters", "stavag_boundary_contrast", "stavag_adj_r2"]
            ].sort_values("macro_f1", ascending=False)
            print(sub.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== TIER 3 scRNA paul15 (leiden_matched_k & kmeans_oracle_k) ===")
    for hd in ("leiden_matched_k", "kmeans_oracle_k", "gmm_oracle_k"):
        print(f"--- {hd} ---")
        print(sc_sum[sc_sum["clustering_head"] == hd].sort_values("macro_f1", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
