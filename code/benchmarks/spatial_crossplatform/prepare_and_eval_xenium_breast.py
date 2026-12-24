import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.adaptive_graph import run_adaptive_spectral_clr, run_denoise_regraph_2step
from baselines.classical_manifold import run_spectral_clustering_embedding
from baselines.spatial_linear import run_banksy, run_graphpca
from eval.clustering_heads import cluster_embedding
from eval.metrics import compute_classification_metrics
from eval.stavag_verification import evaluate_stavag_heldout_boundaries
from realm.iterative_manifold import run_clarim, run_iterative_manifold
from realm.sparse_solver import build_symmetric_knn_affinity




def _select_high_diversity_roi(coords: np.ndarray, labels: np.ndarray, target_n: int = 5000) -> np.ndarray:
    xmin, ymin = coords.min(axis=0)
    xmax, ymax = coords.max(axis=0)
    area = max((xmax - xmin) * (ymax - ymin), 1.0)
    side = float(np.sqrt(area * (float(target_n) / max(len(coords), 1)))) * 1.05
    best_score = -1.0
    best_mask = np.zeros(len(coords), dtype=bool)
    gx = np.linspace(xmin, max(xmin, xmax - side), 12)
    gy = np.linspace(ymin, max(ymin, ymax - side), 12)
    for x0 in gx:
        for y0 in gy:
            m = (coords[:, 0] >= x0) & (coords[:, 0] <= x0 + side) & (coords[:, 1] >= y0) & (coords[:, 1] <= y0 + side)
            cnt = int(np.sum(m))
            if cnt < int(0.65 * target_n) or cnt > int(1.45 * target_n):
                continue
            vals, cts = np.unique(labels[m], return_counts=True)
            if len(vals) < 6:
                continue
            p = cts / float(cnt)
            ent = float(-np.sum(p * np.log(p + 1e-12)))
            has_dcis = int(any("DCIS" in str(v) for v in vals))
            has_inv = int(any("Invasive" in str(v) for v in vals))
            has_imm = int(any(("Macrophage" in str(v) or "T_Cell" in str(v) or "B_Cell" in str(v)) for v in vals))
            score = ent + 0.5 * (has_dcis + has_inv + has_imm)
            if score > best_score:
                best_score = score
                best_mask = m
    return best_mask


def prepare_xenium_rois(raw_dir: Path, proc_dir: Path) -> List[Tuple[str, str, Path]]:
    out_dir = proc_dir / "tier3_ext_xenium_breast"
    out_dir.mkdir(parents=True, exist_ok=True)
    xl = pd.ExcelFile(raw_dir / "GSE243275_Barcode_Cell_Type_Matrices.xlsx")
    specs = [
        ("Xenium_Rep1", "Xenium_FFPE_Human_Breast_Cancer_Rep1_cell_feature_matrix.h5", "Xenium_FFPE_Human_Breast_Cancer_Rep1_cells.csv.gz", "Xenium R1 Fig1-5 (supervised)"),
        ("Xenium_Rep2", "Xenium_FFPE_Human_Breast_Cancer_Rep2_cell_feature_matrix.h5", "Xenium_FFPE_Human_Breast_Cancer_Rep2_cells.csv.gz", "Xenium R2 Fig1-5 (supervised)"),
    ]
    manifest_rows: List[Dict[str, object]] = []
    out_list: List[Tuple[str, str, Path]] = []
    for tag, h5_name, cells_name, sheet_name in specs:
        target = out_dir / f"{tag.lower()}_tumor_roi.h5ad"
        adata = sc.read_10x_h5(raw_dir / h5_name)
        adata.var_names_make_unique()
        if "feature_types" in adata.var.columns:
            adata = adata[:, adata.var["feature_types"] == "Gene Expression"].copy()
        cells_df = pd.read_csv(raw_dir / cells_name)
        cells_df["cell_id_str"] = cells_df["cell_id"].astype(str)
        ann_df = xl.parse(sheet_name)
        ann_df["cell_id_str"] = ann_df["Barcode"].astype(str)
        merged = cells_df[["cell_id_str", "x_centroid", "y_centroid"]].merge(ann_df[["cell_id_str", "Cluster"]], on="cell_id_str", how="inner")
        merged = merged[~merged["Cluster"].astype(str).isin(["Unlabeled", "Not Plotted", "nan", "None"])].copy()
        merged = merged[~merged["Cluster"].astype(str).str.contains("Hybrid", na=False)].copy()
        idx_map = {str(cid): i for i, cid in enumerate(adata.obs_names)}
        keep_rows = [i for i, cid in enumerate(merged["cell_id_str"]) if cid in idx_map]
        merged = merged.iloc[keep_rows].reset_index(drop=True)
        adata_idx = [idx_map[cid] for cid in merged["cell_id_str"]]
        adata = adata[adata_idx, :].copy()
        coords_all = merged[["x_centroid", "y_centroid"]].to_numpy(dtype=np.float64)
        labels_all = merged["Cluster"].astype(str).to_numpy()
        roi_mask = _select_high_diversity_roi(coords_all, labels_all, target_n=5000)
        adata = adata[roi_mask, :].copy()
        coords_roi = coords_all[roi_mask]
        labels_roi = labels_all[roi_mask]
        vals, cts = np.unique(labels_roi, return_counts=True)
        valid_doms = set(vals[cts >= 50].tolist())
        dom_keep = np.array([lbl in valid_doms for lbl in labels_roi], dtype=bool)
        adata = adata[dom_keep, :].copy()
        adata.obsm["spatial"] = coords_roi[dom_keep]
        adata.obs["domain"] = pd.Categorical(labels_roi[dom_keep])

        sc.pp.filter_cells(adata, min_counts=10)
        sc.pp.filter_genes(adata, min_cells=10)
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        X_mat = adata.X.toarray().astype(np.float64) if sparse.issparse(adata.X) else np.asarray(adata.X, dtype=np.float64)
        g_var = np.var(X_mat, axis=0)
        order = np.argsort(g_var)[::-1]
        n_g = adata.n_vars
        n_hvg = min(200, n_g // 2)
        hv = np.zeros(n_g, dtype=bool)
        hv[order[:n_hvg]] = True
        st = ~hv
        adata.var["highly_variable"] = hv
        adata.var["stavag_heldout"] = st
        adata.uns["n_hvg"] = int(np.sum(hv))
        adata.uns["n_stavag_heldout"] = int(np.sum(st))
        adata.write_h5ad(target)
        manifest_rows.append({
            "dataset": "xenium_human_breast",
            "tier": "tier3_blind_singlecell_tumor",
            "modality": "spatial_xenium_imaging",
            "donor_id": tag,
            "slice_id": target.stem,
            "n_obs": int(adata.n_obs),
            "n_vars": int(adata.n_vars),
            "n_hvg": int(np.sum(hv)),
            "n_stavag_heldout": int(np.sum(st)),
            "n_domains": int(adata.obs["domain"].nunique()),
            "contiguous_domains": False,
            "path": str(target),
        })
        out_list.append((tag, target.stem, target))
        print(f"FROZEN_XENIUM {tag} n_obs={adata.n_obs} n_vars={adata.n_vars} hvg={int(np.sum(hv))} st={int(np.sum(st))} K={adata.obs['domain'].nunique()} doms={adata.obs['domain'].value_counts().to_dict()}", flush=True)
    pd.DataFrame(manifest_rows).to_csv(proc_dir / "tier3_ext_xenium_manifest.tsv", sep="\t", index=False)
    return out_list


def main() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "data" / "configs" / "benchmark_protocol.yaml").read_text())
    p2_params = dict(yaml.safe_load((REPO_ROOT / "data" / "configs" / "frozen_phase2_params.yaml").read_text())["parameters"])
    cal_params = dict(yaml.safe_load((REPO_ROOT / "data" / "configs" / "frozen_phase35_calibrated.yaml").read_text())["parameters"])
    thin_thr = float(cfg["metrics"]["thin_domain_fraction_threshold"])

    data_root = Path(os.environ.get("REALM_DATA_ROOT", "data"))
    rois = prepare_xenium_rois(data_root / "raw" / "xenium_breast", data_root / "processed")
    out_dir = data_root / "runs" / "phase5_xenium"
    out_dir.mkdir(parents=True, exist_ok=True)

    methods = [
        "CLARIM",
        "CLARIM-EdgeBasis",
        "CLARIM-Edge",
        "CLARIM-Raw",
        "CLARIM-Macro",
        "CLARIM-Open",
        "GraphPCA",
        "BANKSY",
        "Spectral_Coupled",
        "DenoiseRegraph_2Step",
        "AdaptiveSpectral_CLR",
    ]
    seeds = [11, 19, 29, 41, 53]
    heads = ("leiden_exact_k", "gmm_oracle_k", "kmeans_oracle_k", "leiden_estimated_k")
    rows: List[Dict[str, object]] = []

    for donor_id, slice_id, h5p in rois:
        adata = ad.read_h5ad(h5p)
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
        t0 = time.perf_counter()

        for method in methods:
            for seed in seeds:
                if method == "CLARIM":
                    res = run_clarim(X, coords, variant="CLARIM", compute_commutator=False, seed=seed, **{k: v for k, v in cal_params.items() if k not in ("tilde_eta_s", "tilde_eta_e", "macro_resolution")}, tilde_eta_s=float(cal_params["tilde_eta_s"]), tilde_eta_e=float(cal_params["tilde_eta_e"]), macro_resolution=float(cal_params["macro_resolution"]))
                elif method == "CLARIM-EdgeBasis":
                    res = run_clarim(X, coords, variant="CLARIM-EdgeBasis", compute_commutator=False, seed=seed, **{k: v for k, v in cal_params.items() if k not in ("tilde_eta_s", "tilde_eta_e", "macro_resolution")}, tilde_eta_s=float(cal_params["tilde_eta_s"]), tilde_eta_e=float(cal_params["tilde_eta_e"]), macro_resolution=float(cal_params["macro_resolution"]))
                elif method == "CLARIM-Edge":
                    res = run_clarim(X, coords, variant="CLARIM-Edge", compute_commutator=False, seed=seed, **{k: v for k, v in cal_params.items() if k not in ("tilde_eta_s", "tilde_eta_e", "macro_resolution")}, tilde_eta_s=float(cal_params["tilde_eta_s"]), tilde_eta_e=float(cal_params["tilde_eta_e"]), macro_resolution=float(cal_params["macro_resolution"]))
                elif method == "CLARIM-Raw":
                    res = run_iterative_manifold(X, coords, variant="A4_FullClosedLoop", compute_commutator=False, seed=seed, **p2_params)
                elif method == "CLARIM-Macro":
                    res = run_iterative_manifold(X, coords, variant="A2_MacroOnly", compute_commutator=False, seed=seed, **cal_params)
                elif method == "CLARIM-Open":
                    res = run_iterative_manifold(X, coords, variant="A0_OpenLoop", compute_commutator=False, seed=seed, **cal_params)
                elif method == "GraphPCA":
                    res = run_graphpca(X, coords, lam=2.0, k_spat=6, d=20, seed=seed)
                elif method == "BANKSY":
                    res = run_banksy(X, coords, lam_m=0.8, k_geom=15, d=20, seed=seed)
                elif method == "Spectral_Coupled":
                    res = run_spectral_clustering_embedding(X, coords, k_spat=6, k_expr=15, omega=0.6, d=20, seed=seed)
                elif method == "DenoiseRegraph_2Step":
                    res = run_denoise_regraph_2step(X, coords, k_spat=6, k_expr=15, omega=0.6, d=20, seed=seed)
                elif method == "AdaptiveSpectral_CLR":
                    res = run_adaptive_spectral_clr(X, coords, k_spat=6, k_expr=15, omega=0.6, d=20, seed=seed)
                else:
                    raise ValueError(method)
                Z = res["Z"]
                wsec = float(res["wall_seconds"])
                for hmode in heads:
                    y_pred, hmeta = cluster_embedding(Z, mode=hmode, n_clusters=n_true, seed=seed)
                    k_found = int(hmeta["n_clusters_found"])
                    if hmode in ("leiden_exact_k", "gmm_oracle_k", "kmeans_oracle_k"):
                        assert k_found == n_true
                    cm = compute_classification_metrics(y_true, y_pred, thin_fraction_threshold=thin_thr)
                    sm = evaluate_stavag_heldout_boundaries(X_st, y_pred, ref_adj)
                    rows.append({
                        "dataset": "xenium_human_breast",
                        "donor_id": donor_id,
                        "slice_id": slice_id,
                        "n_obs": int(adata.n_obs),
                        "n_true_clusters": n_true,
                        "method": method,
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
                        "embed_wall_seconds": wsec,
                    })
        print(f"DONE_XENIUM_SLICE {slice_id} sec={time.perf_counter()-t0:.1f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "xenium_blind_cpu_raw.tsv", sep="\t", index=False)
    summ = df.groupby(["clustering_head", "method"], as_index=False)[[
        "macro_f1", "micro_f1", "ari", "ami", "nmi", "thin_domain_mean_f1",
        "n_pred_clusters", "k_abs_error", "stavag_boundary_contrast", "stavag_adj_r2", "embed_wall_seconds"
    ]].mean()
    summ.to_csv(out_dir / "xenium_blind_cpu_summary.tsv", sep="\t", index=False)
    print(summ[summ["clustering_head"].isin(["leiden_exact_k", "gmm_oracle_k"])].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
