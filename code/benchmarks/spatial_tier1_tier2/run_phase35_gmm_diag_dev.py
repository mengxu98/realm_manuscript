import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
import yaml

from eval.clustering_heads import cluster_embedding
from eval.metrics import evaluate_prediction_bundle
from realm.iterative_manifold import run_iterative_manifold
from realm.sparse_solver import build_symmetric_knn_affinity


def _run_slice_diag(
    task: Tuple[str, List[Tuple[str, Dict[str, object]]], List[int], float, float]
) -> List[Dict[str, object]]:
    h5_str, cfg_list, seeds, thin_thr, mcr2_eps2 = task
    adata = ad.read_h5ad(h5_str)
    hv = np.asarray(adata.var["highly_variable"].values, dtype=bool)
    X_sub = adata.X[:, hv]
    X = X_sub.toarray().astype(np.float64) if sparse.issparse(X_sub) else np.asarray(X_sub, dtype=np.float64)
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    y_true = np.asarray(adata.obs["domain"].astype(str).values)
    n_true = int(len(np.unique(y_true)))
    ref_adj = build_symmetric_knn_affinity(coords, k=6)
    contig = bool(adata.uns.get("contiguous_domains", False))
    dataset = str(adata.obs["dataset"].iloc[0])
    donor_id = str(adata.obs["donor_id"].iloc[0])
    slice_id = str(adata.obs["slice_id"].iloc[0])

    rows: List[Dict[str, object]] = []
    for cname, params in cfg_list:
        for seed in seeds:
            out = run_iterative_manifold(X, coords, compute_commutator=False, seed=seed, **params)
            Z = out["Z"]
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
                    contiguous_domains=contig,
                    thin_fraction_threshold=thin_thr,
                    mcr2_eps2=mcr2_eps2,
                    seed=seed,
                )
                rows.append({
                    "config": cname,
                    "clustering_head": head_mode,
                    "dataset": dataset,
                    "donor_id": donor_id,
                    "slice_id": slice_id,
                    "seed": int(seed),
                    "macro_f1": float(m["macro_f1"]),
                    "ari": float(m["ari"]),
                    "nmi": float(m["nmi"]),
                    "thin_domain_mean_f1": float(m["thin_domain_mean_f1"]),
                    "n_pred_clusters": int(m["n_pred_clusters"]),
                    "energy_monotone": bool(out["energy_monotone"]),
                })
    print(f"DONE_GMM_DIAG {slice_id}", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier1-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 19, 29])
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[3]
    cfg = yaml.safe_load((repo_root / "data" / "configs" / "benchmark_protocol.yaml").read_text())
    frozen = yaml.safe_load((repo_root / "data" / "configs" / "frozen_phase2_params.yaml").read_text())
    base = dict(frozen["parameters"])
    thin_thr = float(cfg["metrics"]["thin_domain_fraction_threshold"])
    mcr2_eps2 = float(cfg["metrics"]["mcr2_eps2"])

    def _mk(variant: str = "A4_FullClosedLoop", **overrides) -> Dict[str, object]:
        p = dict(base)
        p.update(overrides)
        p["variant"] = variant
        return p

    cfg_list = [
        ("A0_OpenLoop", _mk(variant="A0_OpenLoop")),
        ("A4_frozen", _mk()),
        ("A4_mres08", _mk(macro_resolution=0.8)),
        ("A4_mres05", _mk(macro_resolution=0.5)),
        ("A4_g004_mres08", _mk(gamma=0.04, macro_resolution=0.8)),
        ("A4_te25_ts40", _mk(tilde_eta_e=2.5, tilde_eta_s=4.0)),
        ("A4_te30_ts50_mres08", _mk(tilde_eta_e=3.0, tilde_eta_s=5.0, macro_resolution=0.8)),
        ("A4_l25_te25_ts40_mres08", _mk(lam=2.5, tilde_eta_e=2.5, tilde_eta_s=4.0, macro_resolution=0.8)),
    ]
    real_paths = sorted([p for p in Path(args.tier1_dir).glob("*.h5ad") if ("hbrc1" in p.name or "maynard" in p.name)])
    tasks = [(str(p), cfg_list, args.seeds, thin_thr, mcr2_eps2) for p in real_paths]

    rows: List[Dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        for r_list in pool.map(_run_slice_diag, tasks):
            rows.extend(r_list)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "phase35_gmm_diag_raw.tsv", sep="\t", index=False)

    sl = df.groupby(["clustering_head", "dataset", "donor_id", "slice_id", "config"], as_index=False)[["macro_f1", "ari", "nmi", "thin_domain_mean_f1"]].mean()
    ds = sl.groupby(["clustering_head", "dataset", "config"], as_index=False)[["macro_f1", "ari", "nmi", "thin_domain_mean_f1"]].mean()
    dq = ds.groupby(["clustering_head", "config"], as_index=False)[["macro_f1", "ari", "nmi", "thin_domain_mean_f1"]].mean()
    ds.to_csv(out_dir / "phase35_gmm_diag_by_dataset.tsv", sep="\t", index=False)
    dq.to_csv(out_dir / "phase35_gmm_diag_donor_equal.tsv", sep="\t", index=False)

    for hd in ("leiden_matched_k", "gmm_oracle_k", "kmeans_oracle_k", "leiden_estimated_k"):
        print(f"\n=== TIER 1 DEV GMM DIAGNOSIS | {hd} (donor-equal) ===")
        sub_q = dq[dq["clustering_head"] == hd].set_index("config")
        hb = ds[(ds["clustering_head"] == hd) & (ds["dataset"] == "hbrc1_visium")].set_index("config")["macro_f1"]
        dl = ds[(ds["clustering_head"] == hd) & (ds["dataset"] == "maynard_dlpfc")].set_index("config")["macro_f1"]
        tbl = pd.DataFrame({
            "donor_eq_f1": sub_q["macro_f1"],
            "hbrc1_f1": hb,
            "dlpfc_f1": dl,
            "donor_eq_ari": sub_q["ari"],
            "donor_eq_nmi": sub_q["nmi"],
        }).sort_values("donor_eq_f1", ascending=False)
        print(tbl.to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
