import json
import os
from pathlib import Path
from typing import Dict, List, Tuple
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.stats import kruskal, mannwhitneyu
from sklearn.metrics import f1_score, roc_auc_score
import umap
import yaml

from baselines.spatial_linear import run_graphpca
from eval.clustering_heads import cluster_embedding
from eval.metrics import compute_classification_metrics
from realm.iterative_manifold import run_iterative_manifold


def _hungarian_align(y_true_int: np.ndarray, y_pred: np.ndarray, n_true: int) -> np.ndarray:
    u_pred = np.unique(y_pred)
    p_map = {int(c): idx for idx, c in enumerate(u_pred)}
    yp = np.array([p_map[int(c)] for c in y_pred], dtype=np.int64)
    n_p = len(u_pred)
    cost = np.zeros((n_p, n_true), dtype=np.int64)
    for pi, ti in zip(yp, y_true_int):
        cost[pi, ti] += 1
    row_ind, col_ind = linear_sum_assignment(-cost)
    mapping = {int(r): int(c) for r, c in zip(row_ind, col_ind)}
    next_extra = n_true
    aligned = np.empty_like(yp)
    for i, pi in enumerate(yp):
        if int(pi) in mapping:
            aligned[i] = mapping[int(pi)]
        else:
            aligned[i] = int(np.argmax(cost[pi])) if cost[pi].sum() > 0 else next_extra
    return aligned


def _edge_stats(A: sparse.csr_matrix, y_true: np.ndarray) -> Dict[str, float]:
    triu = sparse.triu(A, k=1).tocoo()
    w = np.asarray(triu.data, dtype=np.float64)
    same = (y_true[triu.row] == y_true[triu.col])
    w_in = w[same]
    w_cr = w[~same]
    if len(w_in) == 0 or len(w_cr) == 0:
        return {"mean_within": float("nan"), "mean_cross": float("nan"), "ratio": float("nan"), "auroc": float("nan"), "mwu_p": float("nan")}
    auroc = float(roc_auc_score(same.astype(np.int64), w))
    _, pval = mannwhitneyu(w_in, w_cr, alternative="greater")
    return {
        "mean_within": float(np.mean(w_in)),
        "mean_cross": float(np.mean(w_cr)),
        "ratio": float(np.mean(w_in) / max(float(np.mean(w_cr)), 1e-12)),
        "auroc": auroc,
        "mwu_p": float(pval),
    }


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, ranked[i] * m / (i + 1))
        q[order[i]] = val
        prev = val
    return q


def _marker_analysis(adata: ad.AnnData, pred_labels: np.ndarray, domain_names: List[str], markers: List[str], tag: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    hv = set(adata.var_names[np.asarray(adata.var["highly_variable"].values, dtype=bool)])
    st = set(adata.var_names[np.asarray(adata.var["stavag_heldout"].values, dtype=bool)])
    present = [g for g in markers if g in adata.var_names]
    dot_rows: List[Dict[str, object]] = []
    kw_rows: List[Dict[str, object]] = []

    X_all = adata[:, present].X
    X_mat = X_all.toarray().astype(np.float64) if sparse.issparse(X_all) else np.asarray(X_all, dtype=np.float64)
    mu = np.mean(X_mat, axis=0, keepdims=True)
    sd = np.std(X_mat, axis=0, keepdims=True) + 1e-12
    Xz = (X_mat - mu) / sd

    uniq_d = sorted(np.unique(pred_labels))
    for gi, g in enumerate(present):
        groups = [X_mat[pred_labels == d, gi] for d in uniq_d if int(np.sum(pred_labels == d)) >= 3]
        if len(groups) >= 2:
            h_stat, p_val = kruskal(*groups)
        else:
            h_stat, p_val = 0.0, 1.0
        kw_rows.append({
            "dataset": tag,
            "gene": g,
            "is_hvg": g in hv,
            "is_stavag_heldout": g in st,
            "kruskal_H": float(h_stat),
            "p_value": float(p_val),
        })
        for d in uniq_d:
            idx = pred_labels == d
            d_name = domain_names[int(d)] if int(d) < len(domain_names) else f"C{int(d)}"
            dot_rows.append({
                "dataset": tag,
                "gene": g,
                "is_stavag_heldout": g in st,
                "domain_idx": int(d),
                "domain_name": d_name,
                "mean_expr": float(np.mean(X_mat[idx, gi])),
                "mean_z": float(np.mean(Xz[idx, gi])),
                "frac_pos": float(np.mean(X_mat[idx, gi] > 0.0)),
            })

    kw_df = pd.DataFrame(kw_rows)
    if len(kw_df) > 0:
        kw_df["fdr_q"] = _bh_fdr(kw_df["p_value"].values)
    return pd.DataFrame(dot_rows), kw_df


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    cal_params = dict(yaml.safe_load((repo_root / "data" / "configs" / "frozen_phase35_calibrated.yaml").read_text())["parameters"])
    data_root = Path(os.environ.get("REALM_DATA_ROOT", "data"))
    proc = data_root / "processed"
    out_dir = data_root / "runs" / "phase4_bio_viz"
    out_dir.mkdir(parents=True, exist_ok=True)

    slice_specs = [
        ("HBRC1", proc / "tier1_dev" / "hbrc1_visium_blockA_sec1.h5ad", "leiden_matched_k", ["ERBB2", "EPCAM", "ESR1", "KRT8", "MUC1", "FASN", "CD74", "IGHG1", "PTPRC", "COL1A1"]),
        ("HER2_H1", proc / "tier2_ext_her2st" / "her2st_H1.h5ad", "leiden_matched_k", ["ERBB2", "ESR1", "KRT8", "KRT18", "KRT19", "MUC1", "FASN", "CD74", "IGHG1", "CD3D", "COL1A1", "FABP4"]),
        ("DLPFC_151673", proc / "tier2_heldout_validation" / "maynard_dlpfc_151673.h5ad", "gmm_oracle_k", ["MOBP", "MBP", "SNAP25", "PCP4", "HPCAL1", "CCK", "RORB", "AQP4"]),
        ("STARmap_BY3", proc / "tier3_ext_crossplatform" / "starmap_mouse_visual_cortex_by3.h5ad", "leiden_matched_k", []),
    ]

    seed = 11
    traj_rows: List[Dict[str, object]] = []
    dot_dfs: List[pd.DataFrame] = []
    kw_dfs: List[pd.DataFrame] = []
    npz_payload: Dict[str, np.ndarray] = {}
    meta_info: Dict[str, object] = {}

    for tag, h5_path, head_mode, markers in slice_specs:
        adata = ad.read_h5ad(h5_path)
        hv = np.asarray(adata.var["highly_variable"].values, dtype=bool)
        X_sub = adata.X[:, hv]
        X = X_sub.toarray().astype(np.float64) if sparse.issparse(X_sub) else np.asarray(X_sub, dtype=np.float64)
        coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
        y_str = np.asarray(adata.obs["domain"].astype(str).values)
        dom_names = sorted(np.unique(y_str).tolist())
        dom_to_int = {d: i for i, d in enumerate(dom_names)}
        y_int = np.array([dom_to_int[d] for d in y_str], dtype=np.int64)
        n_true = len(dom_names)

        out_a0 = run_iterative_manifold(X, coords, variant="A0_OpenLoop", compute_commutator=False, seed=seed, **cal_params)
        out_gp = run_graphpca(X, coords, d=20, k_spat=6, lam=2.0, seed=seed)
        out_a4 = run_iterative_manifold(X, coords, variant="A4_FullClosedLoop", compute_commutator=False, seed=seed, return_edge_history=True, **cal_params)

        npz_payload[f"{tag}__coords"] = coords
        npz_payload[f"{tag}__y_true"] = y_int
        meta_info[f"{tag}__domains"] = dom_names
        slice_metrics: Dict[str, Dict[str, float]] = {}

        for mname, Z in [("A0_OpenLoop", out_a0["Z"]), ("GraphPCA", out_gp["Z"]), ("A4_Calibrated", out_a4["Z"])]:
            yp_raw, _ = cluster_embedding(Z, mode=head_mode, n_clusters=n_true, seed=seed)
            yp_al = _hungarian_align(y_int, yp_raw, n_true)
            cm = compute_classification_metrics(y_str, yp_raw)
            npz_payload[f"{tag}__{mname}__pred"] = yp_al
            slice_metrics[mname] = {"macro_f1": float(cm["macro_f1"]), "ari": float(cm["ari"]), "nmi": float(cm["nmi"])}

        if tag in ("HBRC1", "HER2_H1", "STARmap_BY3"):
            e0 = float(out_a4["trajectory"][0]["energy"])
            As_hist = out_a4["A_s_history"]
            Ae_hist = out_a4["A_e_history"]
            for t_idx in range(len(out_a4["trajectory"])):
                st_s = _edge_stats(As_hist[t_idx], y_int)
                st_e = _edge_stats(Ae_hist[t_idx], y_int)
                traj_rows.append({
                    "dataset": tag,
                    "iter": int(t_idx),
                    "energy": float(out_a4["trajectory"][t_idx]["energy"]),
                    "rel_energy": float(out_a4["trajectory"][t_idx]["energy"] / max(abs(e0), 1e-12)),
                    "spat_within": st_s["mean_within"],
                    "spat_cross": st_s["mean_cross"],
                    "spat_ratio": st_s["ratio"],
                    "spat_auroc": st_s["auroc"],
                    "spat_mwu_p": st_s["mwu_p"],
                    "expr_within": st_e["mean_within"],
                    "expr_cross": st_e["mean_cross"],
                    "expr_ratio": st_e["ratio"],
                    "expr_auroc": st_e["auroc"],
                    "expr_mwu_p": st_e["mwu_p"],
                })
            if tag == "HBRC1":
                for lbl, A_mat in [("As0", As_hist[0]), ("AsF", As_hist[-1]), ("Ae0", Ae_hist[0]), ("AeF", Ae_hist[-1])]:
                    triu = sparse.triu(A_mat, k=1).tocoo()
                    same = (y_int[triu.row] == y_int[triu.col]).astype(np.int8)
                    npz_payload[f"HBRC1__{lbl}_w"] = np.asarray(triu.data, dtype=np.float32)
                    npz_payload[f"HBRC1__{lbl}_same"] = same

        if markers:
            a4_pred_al = npz_payload[f"{tag}__A4_Calibrated__pred"]
            d_df, k_df = _marker_analysis(adata, a4_pred_al, dom_names, markers, tag)
            dot_dfs.append(d_df)
            kw_dfs.append(k_df)
            if tag == "HBRC1":
                for mg in ("ERBB2", "CD74", "FASN", "EPCAM"):
                    if mg in adata.var_names:
                        vx = adata[:, mg].X
                        npz_payload[f"HBRC1__marker_{mg}"] = (vx.toarray().ravel() if sparse.issparse(vx) else np.asarray(vx).ravel()).astype(np.float32)

        meta_info[f"{tag}__metrics"] = slice_metrics
        print(f"DONE_BIO_SLICE {tag} {slice_metrics}", flush=True)

    adata_sc = ad.read_h5ad(proc / "tier3_locked_test_and_controls" / "paul15_scrna_secondary.h5ad")
    hv_sc = np.asarray(adata_sc.var["highly_variable"].values, dtype=bool)
    X_sc_sub = adata_sc.X[:, hv_sc]
    X_sc = X_sc_sub.toarray().astype(np.float64) if sparse.issparse(X_sc_sub) else np.asarray(X_sc_sub, dtype=np.float64)
    y_sc_str = np.asarray(adata_sc.obs["domain"].astype(str).values)
    sc_doms = sorted(np.unique(y_sc_str).tolist())
    sc_map = {d: i for i, d in enumerate(sc_doms)}
    y_sc_int = np.array([sc_map[d] for d in y_sc_str], dtype=np.int64)
    n_sc = len(sc_doms)

    sc_p = dict(cal_params)
    sc_p["omega"] = 0.0
    out_sc_a0 = run_iterative_manifold(X_sc, None, variant="A0_OpenLoop", compute_commutator=False, seed=seed, **sc_p)
    out_sc_a4 = run_iterative_manifold(X_sc, None, variant="A4_FullClosedLoop", compute_commutator=False, seed=seed, **sc_p)

    um_a0 = umap.UMAP(n_neighbors=15, min_dist=0.3, random_state=seed).fit_transform(out_sc_a0["Z"])
    um_a4 = umap.UMAP(n_neighbors=15, min_dist=0.3, random_state=seed).fit_transform(out_sc_a4["Z"])
    npz_payload["paul15__umap_a0"] = um_a0.astype(np.float32)
    npz_payload["paul15__umap_a4"] = um_a4.astype(np.float32)
    npz_payload["paul15__y_true"] = y_sc_int
    meta_info["paul15__domains"] = sc_doms

    per_state_rows: List[Dict[str, object]] = []
    for mname, Z in [("A0_OpenLoop", out_sc_a0["Z"]), ("A4_Calibrated", out_sc_a4["Z"])]:
        yp_lk, _ = cluster_embedding(Z, mode="leiden_matched_k", n_clusters=n_sc, seed=seed)
        yp_al = _hungarian_align(y_sc_int, yp_lk, n_sc)
        f1s = f1_score(y_sc_int, yp_al, labels=np.arange(n_sc), average=None, zero_division=0)
        for ci, cname in enumerate(sc_doms):
            per_state_rows.append({"method": mname, "state": cname, "f1": float(f1s[ci]), "n_cells": int(np.sum(y_sc_int == ci))})
    pd.DataFrame(per_state_rows).to_csv(out_dir / "paul15_per_state_f1.tsv", sep="\t", index=False)

    for mg in ("Gata1", "Klf1", "Mpo", "Elane", "Irf8", "Prss34", "Pf4", "Car2"):
        if mg in adata_sc.var_names:
            vx = adata_sc[:, mg].X
            npz_payload[f"paul15__marker_{mg}"] = (vx.toarray().ravel() if sparse.issparse(vx) else np.asarray(vx).ravel()).astype(np.float32)

    pd.DataFrame(traj_rows).to_csv(out_dir / "real_edge_purification_trajectories.tsv", sep="\t", index=False)
    pd.concat(dot_dfs, ignore_index=True).to_csv(out_dir / "real_marker_dotplot.tsv", sep="\t", index=False)
    pd.concat(kw_dfs, ignore_index=True).to_csv(out_dir / "real_marker_kruskal_stats.tsv", sep="\t", index=False)
    np.savez_compressed(out_dir / "real_bio_viz_bundle.npz", **npz_payload)
    (out_dir / "real_bio_viz_meta.json").write_text(json.dumps(meta_info, indent=2))
    print("DONE_BIO_BUNDLE_ALL", flush=True)


if __name__ == "__main__":
    main()
