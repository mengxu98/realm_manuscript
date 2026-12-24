import json
import os
from pathlib import Path
from typing import Dict, List
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment
import torch
import yaml

from baselines.deep_spatial_gpu import run_graphst_gpu, run_stagate_gpu
from eval.clustering_heads import cluster_embedding
from eval.metrics import compute_classification_metrics, evaluate_prediction_bundle
from eval.stavag_verification import evaluate_stavag_heldout_boundaries
from realm.sparse_solver import build_symmetric_knn_affinity


def _hungarian_align(y_true_int: np.ndarray, y_pred: np.ndarray, n_true: int) -> np.ndarray:
    u_pred = np.unique(y_pred)
    p_map = {int(c): idx for idx, c in enumerate(u_pred)}
    yp = np.array([p_map[int(c)] for c in y_pred], dtype=np.int64)
    cost = np.zeros((len(u_pred), n_true), dtype=np.int64)
    for pi, ti in zip(yp, y_true_int):
        cost[pi, ti] += 1
    r_ind, c_ind = linear_sum_assignment(-cost)
    mapping = {int(r): int(c) for r, c in zip(r_ind, c_ind)}
    aligned = np.empty_like(yp)
    for i, pi in enumerate(yp):
        aligned[i] = mapping[int(pi)] if int(pi) in mapping else int(np.argmax(cost[pi]))
    return aligned


def main() -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    torch.set_num_threads(4)
    repo_root = Path(__file__).resolve().parents[3]
    cfg = yaml.safe_load((repo_root / "data" / "configs" / "benchmark_protocol.yaml").read_text())
    thin_thr = float(cfg["metrics"]["thin_domain_fraction_threshold"])
    mcr2_eps2 = float(cfg["metrics"]["mcr2_eps2"])

    data_dir = Path(os.environ.get("REALM_DATA_ROOT", "data"))
    out_dir = Path(os.environ.get("REALM_OUT_DIR", "results/spatial_benchmark"))
    out_dir.mkdir(parents=True, exist_ok=True)

    st_path = data_dir / "tier3_ext_crossplatform" / "starmap_mouse_visual_cortex_by3.h5ad"
    ad_st = ad.read_h5ad(st_path)
    hv = np.asarray(ad_st.var["highly_variable"].values, dtype=bool)
    st_mask = np.asarray(ad_st.var["stavag_heldout"].values, dtype=bool)
    X_st_in = ad_st.X[:, hv].toarray().astype(np.float64) if sparse.issparse(ad_st.X[:, hv]) else np.asarray(ad_st.X[:, hv], dtype=np.float64)
    X_st_ho = ad_st.X[:, st_mask].toarray().astype(np.float64) if sparse.issparse(ad_st.X[:, st_mask]) else np.asarray(ad_st.X[:, st_mask], dtype=np.float64)
    coords_st = np.asarray(ad_st.obsm["spatial"], dtype=np.float64)
    y_st = np.asarray(ad_st.obs["domain"].astype(str).values)
    n_st = int(len(np.unique(y_st)))
    ref_st = build_symmetric_knn_affinity(coords_st, k=6)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    st_rows: List[Dict[str, object]] = []
    for method, fn in [("STAGATE_GPU", run_stagate_gpu), ("GraphST_GPU", run_graphst_gpu)]:
        for seed in [11, 19, 29, 41, 53]:
            out = fn(X_st_in, coords_st, k_spat=6, seed=seed)
            Z = out["Z"]
            for hd in ("leiden_estimated_k", "leiden_matched_k", "kmeans_oracle_k", "gmm_oracle_k"):
                yp, _ = cluster_embedding(Z, mode=hd, n_clusters=n_st if hd != "leiden_estimated_k" else None, seed=seed)
                m = evaluate_prediction_bundle(y_st, yp, Z, ref_adj=ref_st, contiguous_domains=True, thin_fraction_threshold=thin_thr, mcr2_eps2=mcr2_eps2, seed=seed)
                sv = evaluate_stavag_heldout_boundaries(X_st_ho, yp, ref_st)
                st_rows.append({
                    "dataset": "starmap_mouse_visual_cortex",
                    "method": method,
                    "gpu_name": gpu_name,
                    "clustering_head": hd,
                    "seed": int(seed),
                    "n_pred_clusters": int(m["n_pred_clusters"]),
                    "macro_f1": float(m["macro_f1"]),
                    "micro_f1": float(m["micro_f1"]),
                    "ari": float(m["ari"]),
                    "ami": float(m["ami"]),
                    "nmi": float(m["nmi"]),
                    "thin_domain_mean_f1": float(m["thin_domain_mean_f1"]),
                    "stavag_boundary_contrast": float(sv["stavag_boundary_contrast"]),
                    "stavag_adj_r2": float(sv["stavag_adj_r2"]),
                    "wall_seconds": float(out["wall_seconds"]),
                    "peak_gpu_mb": float(out["peak_gpu_mb"]),
                })
    df_st = pd.DataFrame(st_rows)
    df_st.to_csv(out_dir / "starmap_gpu_raw.tsv", sep="\t", index=False)
    agg_st = df_st.groupby(["clustering_head", "method", "gpu_name"], as_index=False)[
        ["macro_f1", "micro_f1", "ari", "ami", "nmi", "thin_domain_mean_f1", "n_pred_clusters", "stavag_boundary_contrast", "stavag_adj_r2", "wall_seconds", "peak_gpu_mb"]
    ].mean()
    agg_st.to_csv(out_dir / "starmap_gpu_summary.tsv", sep="\t", index=False)
    print(agg_st.to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)

    viz_specs = [
        ("HBRC1", data_dir / "tier1_dev" / "hbrc1_visium_blockA_sec1.h5ad", "leiden_matched_k"),
        ("HER2_H1", data_dir / "tier2_ext_her2st" / "her2st_H1.h5ad", "leiden_matched_k"),
        ("DLPFC_151673", data_dir / "tier2_heldout_validation" / "maynard_dlpfc_151673.h5ad", "gmm_oracle_k"),
        ("STARmap_BY3", st_path, "leiden_matched_k"),
    ]
    npz_out: Dict[str, np.ndarray] = {}
    meta_out: Dict[str, object] = {}
    for tag, p, hd in viz_specs:
        a = ad.read_h5ad(p)
        hv_m = np.asarray(a.var["highly_variable"].values, dtype=bool)
        Xv = a.X[:, hv_m].toarray().astype(np.float64) if sparse.issparse(a.X[:, hv_m]) else np.asarray(a.X[:, hv_m], dtype=np.float64)
        cv = np.asarray(a.obsm["spatial"], dtype=np.float64)
        ys = np.asarray(a.obs["domain"].astype(str).values)
        doms = sorted(np.unique(ys).tolist())
        dmap = {d: i for i, d in enumerate(doms)}
        yi = np.array([dmap[d] for d in ys], dtype=np.int64)
        k_t = len(doms)
        m_dict: Dict[str, Dict[str, float]] = {}
        for mname, fn in [("GraphST_GPU", run_graphst_gpu), ("STAGATE_GPU", run_stagate_gpu)]:
            res = fn(Xv, cv, k_spat=6, seed=11)
            yp_raw, _ = cluster_embedding(res["Z"], mode=hd, n_clusters=k_t, seed=11)
            yp_al = _hungarian_align(yi, yp_raw, k_t)
            cm = compute_classification_metrics(ys, yp_raw)
            npz_out[f"{tag}__{mname}__pred"] = yp_al
            m_dict[mname] = {"macro_f1": float(cm["macro_f1"]), "ari": float(cm["ari"]), "nmi": float(cm["nmi"])}
        meta_out[tag] = m_dict
        print(f"DONE_GPU_VIZ {tag} {m_dict}", flush=True)

    np.savez_compressed(out_dir / "gpu_spatial_preds.npz", **npz_out)
    (out_dir / "gpu_spatial_preds_meta.json").write_text(json.dumps(meta_out, indent=2))
    print("DONE_PHASE4_V100_ALL", flush=True)


if __name__ == "__main__":
    main()
