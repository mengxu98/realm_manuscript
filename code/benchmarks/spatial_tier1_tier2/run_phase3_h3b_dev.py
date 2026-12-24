import argparse
from concurrent.futures import ProcessPoolExecutor
import json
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


def _run_slice_h3b(task: Tuple[str, Dict[str, object], List[Tuple[str, str, float]], List[int], float, float]) -> List[Dict[str, object]]:
    h5_str, base_params, arms, seeds, thin_thr, mcr2_eps2 = task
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
    for arm_name, variant, mu_val in arms:
        for seed in seeds:
            out = run_iterative_manifold(
                X,
                coords,
                variant=variant,
                commutator_mu=mu_val,
                compute_commutator=(seed == seeds[0]),
                seed=seed,
                **base_params,
            )
            Z = out["Z"]
            for head_mode in ("leiden_estimated_k", "gmm_oracle_k"):
                y_pred, _ = cluster_embedding(
                    Z,
                    mode=head_mode,
                    n_clusters=n_true if head_mode == "gmm_oracle_k" else None,
                    seed=seed,
                )
                metrics = evaluate_prediction_bundle(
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
                    "method": arm_name,
                    "commutator_mu": float(mu_val),
                    "clustering_head": head_mode,
                    "dataset": dataset,
                    "donor_id": donor_id,
                    "slice_id": slice_id,
                    "seed": int(seed),
                    "macro_f1": float(metrics["macro_f1"]),
                    "ari": float(metrics["ari"]),
                    "thin_domain_mean_f1": float(metrics["thin_domain_mean_f1"]),
                    "boundary_f1_hop1": float(metrics["boundary_f1_hop1"]),
                    "energy_monotone": bool(out["energy_monotone"]),
                    "n_components_final": int(out["n_components_final"]),
                    "kappa_full": float(out["kappa_final"]),
                    "kappa_subspace": float(out["kappa_subspace"]),
                    "total_cg_iters": int(out["total_cg_iters"]),
                    "embed_wall_seconds": float(out["wall_seconds"]),
                })
    print(f"DONE_H3B {slice_id}", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 19, 29, 41, 53])
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[3]
    cfg = yaml.safe_load((repo_root / "data" / "configs" / "benchmark_protocol.yaml").read_text())
    frozen = yaml.safe_load((repo_root / "data" / "configs" / "frozen_phase2_params.yaml").read_text())
    base_params = dict(frozen["parameters"])
    thin_thr = float(cfg["metrics"]["thin_domain_fraction_threshold"])
    mcr2_eps2 = float(cfg["metrics"]["mcr2_eps2"])

    arms = [
        ("A0_OpenLoop", "A0_OpenLoop", 0.0),
        ("A4_FullClosedLoop", "A4_FullClosedLoop", 0.0),
        ("A4_CommAligned_mu025", "A4_FullClosedLoop", 0.25),
        ("A4_CommAligned_mu050", "A4_FullClosedLoop", 0.50),
        ("A4_CommAligned_mu100", "A4_FullClosedLoop", 1.00),
    ]
    real_paths = sorted([p for p in Path(args.dev_dir).glob("*.h5ad") if ("hbrc1" in p.name or "maynard" in p.name)])
    tasks = [(str(p), base_params, arms, args.seeds, thin_thr, mcr2_eps2) for p in real_paths]

    rows: List[Dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        for r_list in pool.map(_run_slice_h3b, tasks):
            rows.extend(r_list)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "phase3_h3b_dev_raw.tsv", sep="\t", index=False)

    slice_df = df.groupby(["clustering_head", "dataset", "donor_id", "slice_id", "method"], as_index=False)[
        ["macro_f1", "ari", "thin_domain_mean_f1", "boundary_f1_hop1", "kappa_full", "kappa_subspace", "energy_monotone", "n_components_final", "embed_wall_seconds"]
    ].mean()
    ds_df = slice_df.groupby(["clustering_head", "dataset", "method"], as_index=False)[
        ["macro_f1", "ari", "thin_domain_mean_f1", "boundary_f1_hop1", "kappa_full", "kappa_subspace", "energy_monotone", "n_components_final", "embed_wall_seconds"]
    ].mean()
    donor_eq = ds_df.groupby(["clustering_head", "method"], as_index=False)[
        ["macro_f1", "ari", "thin_domain_mean_f1", "boundary_f1_hop1", "kappa_full", "kappa_subspace", "embed_wall_seconds"]
    ].mean()
    ds_df.to_csv(out_dir / "phase3_h3b_dev_dataset_summary.tsv", sep="\t", index=False)
    donor_eq.to_csv(out_dir / "phase3_h3b_dev_donor_equal.tsv", sep="\t", index=False)

    base_l = donor_eq[(donor_eq["clustering_head"] == "leiden_estimated_k") & (donor_eq["method"] == "A4_FullClosedLoop")].iloc[0]
    base_g = donor_eq[(donor_eq["clustering_head"] == "gmm_oracle_k") & (donor_eq["method"] == "A4_FullClosedLoop")].iloc[0]
    verdict = {"kill_criterion": "Requires BOTH kappa_full or kappa_subspace reduction AND positive donor-equal macro_f1 gain on BOTH clustering heads vs A4_FullClosedLoop", "candidates": {}}
    any_pass = False
    for arm_name, _, _ in arms:
        if not arm_name.startswith("A4_CommAligned"):
            continue
        cl = donor_eq[(donor_eq["clustering_head"] == "leiden_estimated_k") & (donor_eq["method"] == arm_name)].iloc[0]
        cg = donor_eq[(donor_eq["clustering_head"] == "gmm_oracle_k") & (donor_eq["method"] == arm_name)].iloc[0]
        red_full = bool(cl["kappa_full"] < base_l["kappa_full"] - 1e-4)
        red_sub = bool(cl["kappa_subspace"] < base_l["kappa_subspace"] - 1e-4)
        gain_l = float(cl["macro_f1"] - base_l["macro_f1"])
        gain_g = float(cg["macro_f1"] - base_g["macro_f1"])
        passed = bool((red_full or red_sub) and gain_l > 0.002 and gain_g > 0.002)
        if passed:
            any_pass = True
        verdict["candidates"][arm_name] = {
            "kappa_full_delta": float(cl["kappa_full"] - base_l["kappa_full"]),
            "kappa_subspace_delta": float(cl["kappa_subspace"] - base_l["kappa_subspace"]),
            "leiden_macro_f1_delta": gain_l,
            "gmm_macro_f1_delta": gain_g,
            "pass": passed,
        }
    verdict["decision"] = "KEEP_COMMUTATOR_PLUGIN" if any_pass else "KILL_COMMUTATOR_PLUGIN_DEMOTE_TO_DIAGNOSTIC"
    (out_dir / "phase3_h3b_verdict.json").write_text(json.dumps(verdict, indent=2))

    print("\n=== PHASE 3 H3b DEV DONOR-EQUAL SUMMARY ===")
    print(donor_eq.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print("\n=== PHASE 3 H3b VERDICT ===")
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
