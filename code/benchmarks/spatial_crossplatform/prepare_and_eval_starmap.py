import json
import os
from pathlib import Path
from typing import Dict, List
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
import yaml

from eval.clustering_heads import cluster_embedding
from eval.metrics import evaluate_prediction_bundle
from eval.stavag_verification import evaluate_stavag_heldout_boundaries
from spatial_tier1_tier2.prepare_phase0_data import standardize_and_split_genes
from spatial_tier1_tier2.run_phase3_blind_eval import _run_spatial_method
from realm.iterative_manifold import run_iterative_manifold
from realm.sparse_solver import build_symmetric_knn_affinity


def prepare_starmap(raw_h5ad: Path, out_dir: Path, cfg: Dict) -> Path:
    adata = ad.read_h5ad(raw_h5ad)
    if sparse.issparse(adata.X):
        adata.X = adata.X.tocsr().astype(np.float32)
    else:
        adata.X = sparse.csr_matrix(np.asarray(adata.X, dtype=np.float32))
    adata.obs["domain"] = adata.obs["label"].astype(str).values
    if "spatial" not in adata.obsm:
        adata.obsm["spatial"] = np.column_stack([
            adata.obs["X"].astype(np.float64).values,
            adata.obs["Y"].astype(np.float64).values,
        ])
    else:
        adata.obsm["spatial"] = np.asarray(adata.obsm["spatial"], dtype=np.float64)

    cfg_st = json.loads(json.dumps(cfg))
    cfg_st["preprocessing"]["n_hvg"] = min(510, adata.n_vars // 2)
    cfg_st["preprocessing"]["stavag_heldout_genes"]["max_genes"] = min(510, adata.n_vars // 2)
    adata = standardize_and_split_genes(
        adata,
        cfg_st,
        dataset_name="starmap_mouse_visual_cortex",
        donor_id="STARmap_BY3",
        slice_id="STARmap_20180505_BY3",
        tier="tier3_locked_test_and_controls",
        modality="spatial_starmap_imaging",
        contiguous_domains=True,
    )
    target = out_dir / "tier3_ext_crossplatform" / "starmap_mouse_visual_cortex_by3.h5ad"
    target.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(target)
    rec = [{
        "dataset": "starmap_mouse_visual_cortex",
        "tier": "tier3_locked_test_and_controls",
        "modality": "spatial_starmap_imaging",
        "donor_id": "STARmap_BY3",
        "slice_id": "STARmap_20180505_BY3",
        "n_obs": int(adata.n_obs),
        "n_vars": int(adata.n_vars),
        "n_hvg": int(adata.uns["n_hvg"]),
        "n_stavag_heldout": int(adata.uns["n_stavag_heldout"]),
        "n_domains": int(adata.obs["domain"].nunique()),
        "contiguous_domains": True,
        "path": str(target),
    }]
    pd.DataFrame(rec).to_csv(out_dir / "tier3_ext_starmap_manifest.tsv", sep="\t", index=False)
    print(f"FROZEN_STARMAP n_obs={adata.n_obs} n_vars={adata.n_vars} hvg={adata.uns['n_hvg']} stavag={adata.uns['n_stavag_heldout']} doms={adata.obs['domain'].nunique()}", flush=True)
    return target


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    cfg = yaml.safe_load((repo_root / "data" / "configs" / "benchmark_protocol.yaml").read_text())
    p2_params = dict(yaml.safe_load((repo_root / "data" / "configs" / "frozen_phase2_params.yaml").read_text())["parameters"])
    cal_params = dict(yaml.safe_load((repo_root / "data" / "configs" / "frozen_phase35_calibrated.yaml").read_text())["parameters"])
    thin_thr = float(cfg["metrics"]["thin_domain_fraction_threshold"])
    mcr2_eps2 = float(cfg["metrics"]["mcr2_eps2"])

    data_root = Path(os.environ.get("REALM_DATA_ROOT", "data"))
    raw_h5ad = data_root / "raw" / "starmap_by3" / "STARmap_20180505_BY3_1k.h5ad"
    h5_path = prepare_starmap(raw_h5ad, data_root / "processed", cfg)

    adata = ad.read_h5ad(h5_path)
    hv = np.asarray(adata.var["highly_variable"].values, dtype=bool)
    st_mask = np.asarray(adata.var["stavag_heldout"].values, dtype=bool)
    assert not np.any(hv & st_mask)
    X_sub = adata.X[:, hv]
    X = X_sub.toarray().astype(np.float64) if sparse.issparse(X_sub) else np.asarray(X_sub, dtype=np.float64)
    X_st_sub = adata.X[:, st_mask]
    X_st = X_st_sub.toarray().astype(np.float64) if sparse.issparse(X_st_sub) else np.asarray(X_st_sub, dtype=np.float64)
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    y_true = np.asarray(adata.obs["domain"].astype(str).values)
    n_true = int(len(np.unique(y_true)))
    ref_adj = build_symmetric_knn_affinity(coords, k=6)

    methods = [
        "A4_Calibrated",
        "A1_Calibrated",
        "A4_FullClosedLoop",
        "A1_EdgeOnly",
        "A2_MacroOnly",
        "A0_OpenLoop",
        "GraphPCA",
        "BANKSY",
        "Spectral_Coupled",
        "DenoiseRegraph_2Step",
        "AdaptiveSpectral_CLR",
    ]
    seeds = [11, 19, 29, 41, 53]
    rows: List[Dict[str, object]] = []
    for method in methods:
        for seed in seeds:
            if method == "A4_Calibrated":
                res = run_iterative_manifold(X, coords, variant="A4_FullClosedLoop", compute_commutator=False, seed=seed, **cal_params)
            elif method == "A1_Calibrated":
                res = run_iterative_manifold(X, coords, variant="A1_EdgeOnly", compute_commutator=False, seed=seed, **cal_params)
            else:
                res = _run_spatial_method(method, X, coords, p2_params, seed=seed)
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
                    ref_adj=ref_adj,
                    contiguous_domains=True,
                    thin_fraction_threshold=thin_thr,
                    mcr2_eps2=mcr2_eps2,
                    seed=seed,
                )
                st = evaluate_stavag_heldout_boundaries(X_st, y_pred, ref_adj)
                rows.append({
                    "dataset": "starmap_mouse_visual_cortex",
                    "slice_id": "STARmap_20180505_BY3",
                    "method": method,
                    "clustering_head": head_mode,
                    "seed": int(seed),
                    "n_true_domains": n_true,
                    "n_pred_clusters": int(m["n_pred_clusters"]),
                    "macro_f1": float(m["macro_f1"]),
                    "micro_f1": float(m["micro_f1"]),
                    "ari": float(m["ari"]),
                    "ami": float(m["ami"]),
                    "nmi": float(m["nmi"]),
                    "thin_domain_mean_f1": float(m["thin_domain_mean_f1"]),
                    "boundary_f1_hop1": float(m["boundary_f1_hop1"]),
                    "stavag_boundary_contrast": float(st["stavag_boundary_contrast"]),
                    "stavag_adj_r2": float(st["stavag_adj_r2"]),
                })

    out_dir = data_root / "runs" / "phase4_starmap"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "starmap_blind_cpu_raw.tsv", sep="\t", index=False)
    agg = df.groupby(["clustering_head", "method"], as_index=False)[
        ["macro_f1", "micro_f1", "ari", "ami", "nmi", "thin_domain_mean_f1", "n_pred_clusters", "stavag_boundary_contrast", "stavag_adj_r2"]
    ].mean()
    agg.to_csv(out_dir / "starmap_blind_cpu_summary.tsv", sep="\t", index=False)

    for hd in ("leiden_matched_k", "kmeans_oracle_k", "gmm_oracle_k", "leiden_estimated_k"):
        print(f"\n=== STARMAP SINGLE-CELL IMAGING (BLIND CROSS-PLATFORM, K=7) | {hd} ===")
        print(agg[agg["clustering_head"] == hd].sort_values("macro_f1", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
