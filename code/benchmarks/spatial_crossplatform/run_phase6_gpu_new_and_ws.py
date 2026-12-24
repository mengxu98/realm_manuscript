import os
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.clustering_heads import cluster_embedding
from eval.metrics import compute_classification_metrics
from eval.stavag_verification import evaluate_stavag_heldout_boundaries
from realm.sparse_solver import build_symmetric_knn_affinity


def _extract_hvg_dense(adata_in: ad.AnnData) -> np.ndarray:
    hv = np.asarray(adata_in.var["highly_variable"].values, dtype=bool)
    X_sub = adata_in.X[:, hv]
    if sparse.issparse(X_sub):
        return X_sub.toarray().astype(np.float32)
    return np.asarray(X_sub, dtype=np.float32)


def _run_graphst(adata_in: ad.AnnData, seed: int, device: torch.device) -> Tuple[np.ndarray, float, float]:
    from GraphST import GraphST as GraphSTModel
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    ad_work = adata_in.copy()
    if sparse.issparse(ad_work.X):
        ad_work.X = ad_work.X.astype(np.float32)
    else:
        ad_work.X = np.asarray(ad_work.X, dtype=np.float32)
    dtype_mode = "Slide" if ad_work.n_obs > 4800 else "10X"
    model = GraphSTModel.GraphST(ad_work, device=device, epochs=600, random_seed=int(seed), datatype=dtype_mode)
    ad_out = model.train()
    emb = np.asarray(ad_out.obsm["emb"], dtype=np.float64)
    n_comp = min(20, emb.shape[1], emb.shape[0] - 1)
    Z = PCA(n_components=n_comp, random_state=int(seed)).fit_transform(emb)
    torch.cuda.synchronize(device)
    wall = float(time.perf_counter() - t0)
    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
    return np.asarray(Z, dtype=np.float64), wall, peak_mb


def _run_stagate(adata_in: ad.AnnData, seed: int, device: torch.device) -> Tuple[np.ndarray, float, float]:
    import STAGATE_pyG
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    hv = np.asarray(adata_in.var["highly_variable"].values, dtype=bool)
    ad_work = adata_in[:, hv].copy()
    if sparse.issparse(ad_work.X):
        ad_work.X = ad_work.X.astype(np.float32)
    else:
        ad_work.X = np.asarray(ad_work.X, dtype=np.float32)
    STAGATE_pyG.Cal_Spatial_Net(ad_work, k_cutoff=6, model="KNN", verbose=False)
    ad_out = STAGATE_pyG.train_STAGATE(
        ad_work,
        hidden_dims=[512, 30],
        n_epochs=1000,
        lr=0.001,
        weight_decay=1e-4,
        random_seed=int(seed),
        verbose=False,
        device=device,
    )
    Z = np.asarray(ad_out.obsm["STAGATE"], dtype=np.float64)
    torch.cuda.synchronize(device)
    wall = float(time.perf_counter() - t0)
    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
    return Z, wall, peak_mb


def _run_sedr(adata_in: ad.AnnData, seed: int, device: torch.device) -> Tuple[np.ndarray, float, float]:
    import SEDR
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    SEDR.fix_seed(int(seed))
    X_hvg = _extract_hvg_dense(adata_in)
    n_pca = min(200, X_hvg.shape[1], X_hvg.shape[0] - 1)
    X_pca = PCA(n_components=n_pca, random_state=int(seed)).fit_transform(X_hvg).astype(np.float32)
    ad_work = adata_in.copy()
    n_neigh = min(12, max(6, ad_work.n_obs - 2))
    graph_dict = SEDR.graph_construction(ad_work, n=n_neigh, mode="KNN")
    sedr_net = SEDR.Sedr(X_pca, graph_dict, mode="clustering", device=str(device))
    sedr_net.train_with_dec(N=1)
    Z, _, _, _ = sedr_net.process()
    torch.cuda.synchronize(device)
    wall = float(time.perf_counter() - t0)
    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
    return np.asarray(Z, dtype=np.float64), wall, peak_mb


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["new_cohorts", "ws_probe"])
    parser.add_argument("--method", required=True, choices=["GraphST_Official", "STAGATE_Official", "SEDR_Official"])
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    cfg = yaml.safe_load((REPO_ROOT / "data" / "configs" / "benchmark_protocol.yaml").read_text())
    thin_thr = float(cfg["metrics"]["thin_domain_fraction_threshold"])
    data_root = Path(os.environ.get("REALM_DATA_ROOT", "data"))
    out_dir = Path(os.environ.get("REALM_OUT_DIR", "results/spatial_benchmark"))
    out_dir.mkdir(parents=True, exist_ok=True)

    runners = {
        "GraphST_Official": _run_graphst,
        "STAGATE_Official": _run_stagate,
        "SEDR_Official": _run_sedr,
    }
    fn = runners[args.method]

    if args.mode == "ws_probe":
        h5p = data_root / "tier3_ext_xenium_breast" / "xenium_rep1_ws.h5ad"
        adata = ad.read_h5ad(h5p)
        st_mask = np.asarray(adata.var["stavag_heldout"].values, dtype=bool)
        X_st_sub = adata.X[:, st_mask]
        X_st = X_st_sub.toarray().astype(np.float64) if sparse.issparse(X_st_sub) else np.asarray(X_st_sub, dtype=np.float64)
        coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
        y_true = np.asarray(adata.obs["domain"].astype(str).values)
        n_true = int(len(np.unique(y_true)))
        ref_adj = build_symmetric_knn_affinity(coords, k=6)
        status: Dict[str, object] = {"method": args.method, "gpu_name": gpu_name, "n_obs": int(adata.n_obs)}
        try:
            Z, wall, peak_mb = fn(adata, seed=11, device=device)
            status["ok"] = True
            status["embed_wall_seconds"] = wall
            status["peak_gpu_mb"] = peak_mb
            head_res: Dict[str, object] = {}
            for hmode in ("gmm_oracle_k", "kmeans_oracle_k", "leiden_exact_k"):
                y_pred, hmeta = cluster_embedding(Z, mode=hmode, n_clusters=n_true, seed=11)
                cm = compute_classification_metrics(y_true, y_pred, thin_fraction_threshold=thin_thr)
                sm = evaluate_stavag_heldout_boundaries(X_st, y_pred, ref_adj)
                head_res[hmode] = {
                    "macro_f1": float(cm["macro_f1"]),
                    "ari": float(cm["ari"]),
                    "nmi": float(cm["nmi"]),
                    "thin_domain_mean_f1": float(cm["thin_domain_mean_f1"]),
                    "stavag_adj_r2": float(sm["stavag_adj_r2"]),
                }
            status["heads"] = head_res
        except Exception as exc:
            status["ok"] = False
            status["error_type"] = type(exc).__name__
            status["error_message"] = str(exc)[:400]
        (out_dir / f"ws_probe_{args.method}.json").write_text(json.dumps(status, indent=2))
        print(f"WS_PROBE {args.method}: {json.dumps(status)}", flush=True)
        return

    slices = [
        ("tier3_blind_external_reinforce", "mouse_brain_ant1", "MBA1", data_root / "tier3_ext_new_cohorts" / "mouse_brain_ant1.h5ad"),
        ("tier3_blind_external_reinforce", "melanoma_thrane", "Melanoma_ST", data_root / "tier3_ext_new_cohorts" / "melanoma_thrane.h5ad"),
    ]
    seeds = [11, 19, 29, 41, 53]
    heads = ("leiden_exact_k", "gmm_oracle_k", "kmeans_oracle_k", "leiden_estimated_k")
    rows: List[Dict[str, object]] = []
    for tier, dataset, donor_id, h5p in slices:
        adata = ad.read_h5ad(h5p)
        slice_id = h5p.stem
        st_mask = np.asarray(adata.var["stavag_heldout"].values, dtype=bool)
        X_st_sub = adata.X[:, st_mask]
        X_st = X_st_sub.toarray().astype(np.float64) if sparse.issparse(X_st_sub) else np.asarray(X_st_sub, dtype=np.float64)
        coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
        y_true = np.asarray(adata.obs["domain"].astype(str).values)
        n_true = int(len(np.unique(y_true)))
        ref_adj = build_symmetric_knn_affinity(coords, k=6)
        for seed in seeds:
            Z, wall, peak_mb = fn(adata, seed=seed, device=device)
            for hmode in heads:
                y_pred, hmeta = cluster_embedding(Z, mode=hmode, n_clusters=n_true, seed=seed)
                k_found = int(hmeta["n_clusters_found"])
                if hmode in ("leiden_exact_k", "gmm_oracle_k", "kmeans_oracle_k"):
                    assert k_found == n_true
                cm = compute_classification_metrics(y_true, y_pred, thin_fraction_threshold=thin_thr)
                sm = evaluate_stavag_heldout_boundaries(X_st, y_pred, ref_adj)
                rows.append({
                    "tier": tier,
                    "dataset": dataset,
                    "donor_id": donor_id,
                    "slice_id": slice_id,
                    "n_obs": int(adata.n_obs),
                    "n_true_clusters": n_true,
                    "method": args.method,
                    "gpu_name": gpu_name,
                    "seed": seed,
                    "clustering_head": hmode,
                    "n_pred_clusters": k_found,
                    "k_abs_error": abs(k_found - n_true),
                    "macro_f1": float(cm["macro_f1"]),
                    "micro_f1": float(cm["micro_f1"]),
                    "balanced_accuracy": float(cm["balanced_accuracy"]),
                    "ari": float(cm["ari"]),
                    "ami": float(cm["ami"]),
                    "nmi": float(cm["nmi"]),
                    "thin_domain_mean_f1": float(cm["thin_domain_mean_f1"]),
                    "stavag_boundary_contrast": float(sm["stavag_boundary_contrast"]),
                    "stavag_adj_r2": float(sm["stavag_adj_r2"]),
                    "embed_wall_seconds": wall,
                    "peak_gpu_mb": peak_mb,
                })
        print(f"DONE_GPU {args.method} {slice_id}", flush=True)
    pd.DataFrame(rows).to_csv(out_dir / f"new_spatial_{args.method}_raw.tsv", sep="\t", index=False)
    print(f"ALL_DONE_GPU {args.method}", flush=True)


if __name__ == "__main__":
    main()
