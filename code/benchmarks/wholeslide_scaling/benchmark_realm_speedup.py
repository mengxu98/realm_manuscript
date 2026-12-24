import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.clustering_heads import cluster_embedding
from eval.metrics import compute_classification_metrics
from realm.iterative_manifold import run_realm


def _subspace_min_cos(Z1: np.ndarray, Z2: np.ndarray) -> float:
    Q1, _ = np.linalg.qr(Z1 - np.mean(Z1, axis=0, keepdims=True), mode="reduced")
    Q2, _ = np.linalg.qr(Z2 - np.mean(Z2, axis=0, keepdims=True), mode="reduced")
    svals = np.linalg.svd(Q1.T @ Q2, compute_uv=False)
    return float(np.min(np.clip(svals, 0.0, 1.0)))


def _make_large_synthetic_manifold(n_spots: int, n_genes: int = 2000, n_domains: int = 10, seed: int = 11) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    side = int(np.ceil(np.sqrt(n_spots)))
    gx, gy = np.meshgrid(np.linspace(0.0, 1.0, side), np.linspace(0.0, 1.0, side))
    coords = np.column_stack([gx.ravel(), gy.ravel()])[:n_spots]
    angle = np.arctan2(coords[:, 1] - 0.5, coords[:, 0] - 0.5)
    radius = np.hypot(coords[:, 0] - 0.5, coords[:, 1] - 0.5)
    y = (np.floor(((angle + np.pi) / (2.0 * np.pi)) * (n_domains // 2)).astype(np.int64) % (n_domains // 2))
    y = y + (radius > 0.32).astype(np.int64) * (n_domains // 2)
    U_low = rng.normal(0.0, 0.25, size=(n_spots, 20)).astype(np.float32)
    centers = rng.normal(0.0, 1.8, size=(n_domains, 20)).astype(np.float32)
    U_low += centers[y]
    W_load = rng.normal(0.0, 1.0 / np.sqrt(20.0), size=(20, n_genes)).astype(np.float32)
    X = (U_low @ W_load + rng.normal(0.0, 0.4, size=(n_spots, n_genes)).astype(np.float32))
    return X, coords


def main() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "data" / "configs" / "benchmark_protocol.yaml").read_text())
    cal_params = dict(yaml.safe_load((REPO_ROOT / "data" / "configs" / "frozen_phase35_calibrated.yaml").read_text())["parameters"])
    thin_thr = float(cfg["metrics"]["thin_domain_fraction_threshold"])
    data_root = Path(os.environ.get("REALM_DATA_ROOT", "data"))
    proc = data_root / "processed"
    out_dir = data_root / "runs" / "phase7_realm_cpp"
    out_dir.mkdir(parents=True, exist_ok=True)

    kw_base = {k: v for k, v in cal_params.items() if k not in ("tilde_eta_s", "tilde_eta_e", "macro_resolution")}
    tes = float(cal_params["tilde_eta_s"])
    tee = float(cal_params["tilde_eta_e"])
    mres = float(cal_params["macro_resolution"])

    parity_specs: List[Tuple[str, Path, bool]] = [
        ("HBRC1", proc / "tier1_dev" / "hbrc1_visium_blockA_sec1.h5ad", True),
        ("DLPFC_151673", proc / "tier2_heldout_validation" / "maynard_dlpfc_151673.h5ad", True),
        ("HER2_H1", proc / "tier2_ext_her2st" / "her2st_H1.h5ad", True),
        ("STARmap_BY3", proc / "tier3_ext_crossplatform" / "starmap_mouse_visual_cortex_by3.h5ad", True),
        ("Xenium_Rep1_ROI", proc / "tier3_ext_xenium_breast" / "xenium_rep1_tumor_roi.h5ad", True),
        ("Mouse_Brain_Ant1", proc / "tier3_ext_new_cohorts" / "mouse_brain_ant1.h5ad", True),
        ("Melanoma_Thrane", proc / "tier3_ext_new_cohorts" / "melanoma_thrane.h5ad", True),
        ("PBMC3k", proc / "tier3_locked_test_and_controls" / "pbmc3k_scrna_human.h5ad", False),
    ]

    parity_rows: List[Dict[str, object]] = []
    for name, h5p, is_spatial in parity_specs:
        adata = ad.read_h5ad(h5p)
        hv = np.asarray(adata.var["highly_variable"].values, dtype=bool)
        X_sub = adata.X[:, hv]
        X = X_sub.toarray().astype(np.float64) if sparse.issparse(X_sub) else np.asarray(X_sub, dtype=np.float64)
        coords: Optional[np.ndarray] = np.asarray(adata.obsm["spatial"], dtype=np.float64) if is_spatial else None
        y_true = np.asarray(adata.obs["domain"].astype(str).values)
        n_true = int(len(np.unique(y_true)))
        kw_run = dict(kw_base)
        if not is_spatial:
            kw_run["omega"] = 0.0

        res_py = run_realm(X, coords, tilde_eta_s=tes, tilde_eta_e=tee, macro_resolution=mres, backend="python", seed=11, compute_commutator=False, **kw_run)
        res_cpp_warm = run_realm(X, coords, tilde_eta_s=tes, tilde_eta_e=tee, macro_resolution=mres, backend="cpp", seed=11, **kw_run)
        res_cpp = run_realm(X, coords, tilde_eta_s=tes, tilde_eta_e=tee, macro_resolution=mres, backend="cpp", seed=11, **kw_run)

        z_diff = float(np.linalg.norm(res_py["Z"] - res_cpp["Z"]) / (np.linalg.norm(res_py["Z"]) + 1e-12))
        e_diff = float(abs(float(res_py["energy_final"]) - float(res_cpp["energy_final"])))
        sub_cos = _subspace_min_cos(res_py["Z"], res_cpp["Z"])
        yp_py, _ = cluster_embedding(res_py["Z"], mode="kmeans_oracle_k", n_clusters=n_true, seed=11)
        yp_cpp, _ = cluster_embedding(res_cpp["Z"], mode="kmeans_oracle_k", n_clusters=n_true, seed=11)
        cm_py = compute_classification_metrics(y_true, yp_py, thin_fraction_threshold=thin_thr)
        cm_cpp = compute_classification_metrics(y_true, yp_cpp, thin_fraction_threshold=thin_thr)
        sp = float(res_py["wall_seconds"]) / max(float(res_cpp["wall_seconds"]), 1e-6)
        parity_rows.append({
            "cohort": name,
            "n_obs": int(adata.n_obs),
            "n_hvg": int(X.shape[1]),
            "py_wall_s": float(res_py["wall_seconds"]),
            "cpp_wall_s": float(res_cpp["wall_seconds"]),
            "speedup": sp,
            "energy_py": float(res_py["energy_final"]),
            "energy_cpp": float(res_cpp["energy_final"]),
            "energy_abs_diff": e_diff,
            "z_rel_diff": z_diff,
            "subspace_min_cos": sub_cos,
            "km_f1_py": float(cm_py["macro_f1"]),
            "km_f1_cpp": float(cm_cpp["macro_f1"]),
            "km_ari_py": float(cm_py["ari"]),
            "km_ari_cpp": float(cm_cpp["ari"]),
            "cpp_monotone": bool(res_cpp["energy_monotone"]),
            "cpp_max_cg_res": float(res_cpp["max_cg_rel_residual"]),
        })
        print(
            f"PARITY {name:18s} n={adata.n_obs:6d} py={res_py['wall_seconds']:6.2f}s cpp={res_cpp['wall_seconds']:6.2f}s "
            f"speedup={sp:5.2f}x e_diff={e_diff:.2e} z_rel={z_diff:.2e} cos={sub_cos:.6f} f1={cm_py['macro_f1']:.4f}/{cm_cpp['macro_f1']:.4f}",
            flush=True,
        )

    pd.DataFrame(parity_rows).to_csv(out_dir / "realm_parity_and_speedup.tsv", sep="\t", index=False)

    ws_rows: List[Dict[str, object]] = []
    for tag, fname in [
        ("Xenium_Rep1_WS", "xenium_rep1_ws.h5ad"),
        ("Xenium_Rep2_WS", "xenium_rep2_ws.h5ad"),
    ]:
        adata = ad.read_h5ad(proc / "tier3_ext_xenium_breast" / fname)
        hv = np.asarray(adata.var["highly_variable"].values, dtype=bool)
        X_sub = adata.X[:, hv]
        X = X_sub.toarray().astype(np.float64) if sparse.issparse(X_sub) else np.asarray(X_sub, dtype=np.float64)
        coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
        y_true = np.asarray(adata.obs["domain"].astype(str).values)
        n_true = int(len(np.unique(y_true)))
        for seed in (11, 19, 29):
            res_cpp = run_realm(X, coords, tilde_eta_s=tes, tilde_eta_e=tee, macro_resolution=mres, backend="cpp", seed=seed, **kw_base)
            rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
            yp_km, _ = cluster_embedding(res_cpp["Z"], mode="kmeans_oracle_k", n_clusters=n_true, seed=seed)
            cm_km = compute_classification_metrics(y_true, yp_km, thin_fraction_threshold=thin_thr)
            ws_rows.append({
                "cohort": tag,
                "n_obs": int(adata.n_obs),
                "n_hvg": int(X.shape[1]),
                "seed": seed,
                "cpp_wall_s": float(res_cpp["wall_seconds"]),
                "peak_rss_mb": rss_mb,
                "total_cg_iters": int(res_cpp["total_cg_iters"]),
                "max_cg_rel_res": float(res_cpp["max_cg_rel_residual"]),
                "energy_monotone": bool(res_cpp["energy_monotone"]),
                "km_macro_f1": float(cm_km["macro_f1"]),
                "km_ari": float(cm_km["ari"]),
                "km_nmi": float(cm_km["nmi"]),
            })
            print(
                f"WS_CPP {tag} seed={seed} n={adata.n_obs} wall={res_cpp['wall_seconds']:.2f}s rss={rss_mb:.1f}MB "
                f"km_f1={cm_km['macro_f1']:.4f} km_ari={cm_km['ari']:.4f} mono={res_cpp['energy_monotone']}",
                flush=True,
            )
    pd.DataFrame(ws_rows).to_csv(out_dir / "realm_wholeslide.tsv", sep="\t", index=False)

    scale_rows: List[Dict[str, object]] = []
    for n_spots in (5000, 20000, 50000, 100000, 200000):
        X, coords = _make_large_synthetic_manifold(n_spots=n_spots, n_genes=2000, seed=11)
        res_cpp = run_realm(X, coords, tilde_eta_s=tes, tilde_eta_e=tee, macro_resolution=mres, backend="cpp", seed=11, **kw_base)
        rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
        scale_rows.append({
            "n_spots": int(n_spots),
            "n_genes": 2000,
            "cpp_wall_s": float(res_cpp["wall_seconds"]),
            "peak_rss_mb": rss_mb,
            "total_cg_iters": int(res_cpp["total_cg_iters"]),
            "max_cg_rel_res": float(res_cpp["max_cg_rel_residual"]),
            "energy_monotone": bool(res_cpp["energy_monotone"]),
        })
        print(
            f"SCALE_CPP n={n_spots:6d} wall={res_cpp['wall_seconds']:7.2f}s rss={rss_mb:7.1f}MB "
            f"cg={res_cpp['total_cg_iters']} res={res_cpp['max_cg_rel_residual']:.2e} mono={res_cpp['energy_monotone']}",
            flush=True,
        )
        del X, coords

    df_sc = pd.DataFrame(scale_rows)
    df_sc.to_csv(out_dir / "realm_scaling.tsv", sep="\t", index=False)
    slope = float(np.polyfit(np.log(df_sc["n_spots"].values), np.log(df_sc["cpp_wall_s"].values), 1)[0])
    print(f"CPP_SCALING_SLOPE = {slope:.4f}", flush=True)
    print("ALL_REALM_CPP_BENCH_DONE", flush=True)


if __name__ == "__main__":
    main()
