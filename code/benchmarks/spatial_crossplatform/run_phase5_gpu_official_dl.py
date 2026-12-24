import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from GraphST import GraphST as GraphSTModel
import STAGATE_pyG
from eval.clustering_heads import cluster_embedding
from eval.metrics import compute_classification_metrics
from eval.stavag_verification import evaluate_stavag_heldout_boundaries
from realm.sparse_solver import build_symmetric_knn_affinity


def _hungarian_align(y_true_int: np.ndarray, y_pred: np.ndarray, n_true: int) -> np.ndarray:
    pred_u = np.unique(y_pred)
    cost = np.zeros((len(pred_u), n_true), dtype=np.int64)
    for pi, pv in enumerate(pred_u):
        mask = y_pred == pv
        for ti in range(n_true):
            cost[pi, ti] = int(np.sum(mask & (y_true_int == ti)))
    r_ind, c_ind = linear_sum_assignment(-cost)
    mapping: Dict[int, int] = {}
    for ri, ci in zip(r_ind, c_ind):
        mapping[int(pred_u[ri])] = int(ci)
    nxt = n_true
    for pv in pred_u:
        if int(pv) not in mapping:
            mapping[int(pv)] = nxt
            nxt += 1
    return np.array([mapping[int(v)] for v in y_pred], dtype=np.int64)


def _run_official_graphst(adata_in: ad.AnnData, seed: int, device: torch.device) -> Tuple[np.ndarray, float, float]:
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


def _run_official_stagate(adata_in: ad.AnnData, seed: int, device: torch.device) -> Tuple[np.ndarray, float, float]:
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=["GraphST_Official", "STAGATE_Official"])
    parser.add_argument("--slice-set", default="all", choices=["all", "xenium_only"])
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    cfg = yaml.safe_load((REPO_ROOT / "data" / "configs" / "benchmark_protocol.yaml").read_text())
    thin_thr = float(cfg["metrics"]["thin_domain_fraction_threshold"])

    data_root = Path(os.environ.get("REALM_DATA_ROOT", "data"))
    out_dir = Path(os.environ.get("REALM_OUT_DIR", "results/spatial_benchmark"))
    out_dir.mkdir(parents=True, exist_ok=True)

    slices: List[Tuple[str, str, str, Path]] = []
    if args.slice_set == "all":
        slices.append(("tier1_dev", "hbrc1_visium", "HBRC1", data_root / "tier1_dev" / "hbrc1_visium_blockA_sec1.h5ad"))
        for sid in ("151507", "151508", "151509", "151510"):
            slices.append(("tier1_dev", "maynard_dlpfc", "Br5292", data_root / "tier1_dev" / f"maynard_dlpfc_{sid}.h5ad"))
        for sid in ("151669", "151670", "151671", "151672"):
            slices.append(("tier2_heldout_validation", "maynard_dlpfc", "Br5595", data_root / "tier2_heldout_validation" / f"maynard_dlpfc_{sid}.h5ad"))
        for sid in ("151673", "151674", "151675", "151676"):
            slices.append(("tier2_heldout_validation", "maynard_dlpfc", "Br8100", data_root / "tier2_heldout_validation" / f"maynard_dlpfc_{sid}.h5ad"))
        for d_id, fname in [
            ("HER2_A", "her2st_A1.h5ad"),
            ("HER2_B", "her2st_B1.h5ad"),
            ("HER2_C", "her2st_C1.h5ad"),
            ("HER2_D", "her2st_D1.h5ad"),
            ("HER2_E", "her2st_E1.h5ad"),
            ("HER2_F", "her2st_F1.h5ad"),
            ("HER2_G", "her2st_G2.h5ad"),
            ("HER2_H", "her2st_H1.h5ad"),
        ]:
            slices.append(("tier2_heldout_validation", "her2st_breast_cancer", d_id, data_root / "tier2_ext_her2st" / fname))
        slices.append(("tier3_ext_crossplatform", "starmap_visual_cortex", "STARmap_BY3", data_root / "tier3_ext_crossplatform" / "starmap_mouse_visual_cortex_by3.h5ad"))
    else:
        for d_id, fname in [
            ("Xenium_Rep1", "xenium_rep1_tumor_roi.h5ad"),
            ("Xenium_Rep2", "xenium_rep2_tumor_roi.h5ad"),
        ]:
            slices.append(("tier3_blind_singlecell_tumor", "xenium_human_breast", d_id, data_root / "tier3_ext_xenium_breast" / fname))

    seeds = [11, 19, 29, 41, 53]
    heads = ("leiden_exact_k", "gmm_oracle_k", "kmeans_oracle_k", "leiden_estimated_k")
    viz_targets = {
        "hbrc1_visium_blockA_sec1": ("HBRC1", "leiden_exact_k"),
        "her2st_H1": ("HER2_H1", "leiden_exact_k"),
        "maynard_dlpfc_151673": ("DLPFC_151673", "gmm_oracle_k"),
        "starmap_mouse_visual_cortex_by3": ("STARmap_BY3", "leiden_exact_k"),
        "xenium_rep1_tumor_roi": ("Xenium_Rep1", "leiden_exact_k"),
    }

    rows: List[Dict[str, object]] = []
    viz_npz: Dict[str, np.ndarray] = {}
    viz_meta: Dict[str, object] = {}

    for tier, dataset, donor_id, h5p in slices:
        if not h5p.is_file():
            print(f"SKIP_MISSING {h5p}", flush=True)
            continue
        adata = ad.read_h5ad(h5p)
        slice_id = h5p.stem
        st_mask = np.asarray(adata.var["stavag_heldout"].values, dtype=bool)
        X_st_sub = adata.X[:, st_mask]
        X_st = X_st_sub.toarray().astype(np.float64) if sparse.issparse(X_st_sub) else np.asarray(X_st_sub, dtype=np.float64)
        coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
        y_true = np.asarray(adata.obs["domain"].astype(str).values)
        dom_names = sorted(np.unique(y_true).tolist())
        dmap = {d: i for i, d in enumerate(dom_names)}
        y_int = np.array([dmap[d] for d in y_true], dtype=np.int64)
        n_true = len(dom_names)
        ref_adj = build_symmetric_knn_affinity(coords, k=6)
        cand_preds: List[Tuple[float, int, np.ndarray, float, float]] = []

        for seed in seeds:
            if args.method == "GraphST_Official":
                Z, wall, peak_mb = _run_official_graphst(adata, seed=seed, device=device)
            else:
                Z, wall, peak_mb = _run_official_stagate(adata, seed=seed, device=device)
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
                if slice_id in viz_targets and hmode == viz_targets[slice_id][1]:
                    cand_preds.append((float(cm["macro_f1"]), seed, _hungarian_align(y_int, y_pred, n_true), float(cm["ari"]), float(cm["nmi"])))
        if slice_id in viz_targets and cand_preds:
            tag = viz_targets[slice_id][0]
            cand_preds.sort(key=lambda x: x[0])
            med = cand_preds[len(cand_preds) // 2]
            f1s = [x[0] for x in cand_preds]
            aris = [x[3] for x in cand_preds]
            nmis = [x[4] for x in cand_preds]
            viz_npz[f"{tag}__{args.method}__pred"] = med[2]
            viz_meta[tag] = {
                "med_seed": int(med[1]),
                "med_macro_f1": float(med[0]),
                "med_ari": float(med[3]),
                "mean_macro_f1": float(np.mean(f1s)),
                "sd_macro_f1": float(np.std(f1s, ddof=1)),
                "mean_ari": float(np.mean(aris)),
                "sd_ari": float(np.std(aris, ddof=1)),
                "mean_nmi": float(np.mean(nmis)),
                "sd_nmi": float(np.std(nmis, ddof=1)),
            }
        print(f"DONE_OFFICIAL_GPU {args.method} {slice_id} n={adata.n_obs}", flush=True)

    sfx = f"{args.method}_{args.slice_set}"
    pd.DataFrame(rows).to_csv(out_dir / f"{sfx}_raw.tsv", sep="\t", index=False)
    np.savez_compressed(out_dir / f"{sfx}_viz.npz", **viz_npz)
    (out_dir / f"{sfx}_viz_meta.json").write_text(json.dumps(viz_meta, indent=2))
    print(f"ALL_DONE {sfx}", flush=True)


if __name__ == "__main__":
    main()
