import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from eval.metrics import donor_paired_bootstrap


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--blind-dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.blind_dir)
    sp_cpu = pd.read_csv(out_dir / "phase3_spatial_cpu_raw.tsv", sep="\t")
    gpu_path = out_dir / "phase3_spatial_gpu_raw.tsv"
    if gpu_path.exists():
        sp_all = pd.concat([sp_cpu, pd.read_csv(gpu_path, sep="\t")], ignore_index=True)
    else:
        sp_all = sp_cpu.copy()

    metric_cols = [
        "macro_f1",
        "balanced_accuracy",
        "ari",
        "ami",
        "thin_domain_mean_f1",
        "thin_domain_mean_iou",
        "boundary_f1_hop1",
        "frozen_ref_cross_boundary_ap_delta",
        "subspace_leakage_1m_cos2",
        "stavag_boundary_contrast",
        "stavag_boundary_auroc",
        "stavag_variance_r2",
        "n_pred_clusters",
        "kappa_full",
        "kappa_subspace",
        "embed_wall_seconds",
    ]
    slice_df = sp_all.groupby(["tier", "clustering_head", "dataset", "donor_id", "slice_id", "method"], as_index=False)[metric_cols].mean()
    slice_df.to_csv(out_dir / "phase3_spatial_slice_means.tsv", sep="\t", index=False)

    t2 = slice_df[slice_df["tier"] == "tier2_heldout_validation"].copy()
    t2_donor = t2.groupby(["clustering_head", "donor_id", "method"], as_index=False)[metric_cols].mean()
    t2_overall = t2_donor.groupby(["clustering_head", "method"], as_index=False)[metric_cols].mean()
    t2_donor.to_csv(out_dir / "phase3_tier2_by_donor.tsv", sep="\t", index=False)
    t2_overall.to_csv(out_dir / "phase3_tier2_donor_equal.tsv", sep="\t", index=False)

    all_donor = slice_df.groupby(["clustering_head", "dataset", "donor_id", "method"], as_index=False)[metric_cols].mean()
    all_overall = all_donor.groupby(["clustering_head", "method"], as_index=False)[metric_cols].mean()
    all_donor.to_csv(out_dir / "phase3_all_real_by_donor.tsv", sep="\t", index=False)
    all_overall.to_csv(out_dir / "phase3_all_real_donor_equal.tsv", sep="\t", index=False)

    boot_rows = []
    for scope_name, sub_scope in [("tier2_heldout", t2), ("all_4_real_donors", slice_df)]:
        for head in ("leiden_estimated_k", "gmm_oracle_k"):
            sh = sub_scope[sub_scope["clustering_head"] == head]
            a_df = sh[sh["method"] == "A4_FullClosedLoop"].set_index("slice_id")
            for comp in sorted(sh["method"].unique()):
                if comp == "A4_FullClosedLoop":
                    continue
                b_df = sh[sh["method"] == comp].set_index("slice_id")
                common = a_df.index.intersection(b_df.index)
                for metric in ("macro_f1", "ari", "thin_domain_mean_f1", "boundary_f1_hop1", "stavag_boundary_contrast", "stavag_variance_r2"):
                    res_b = donor_paired_bootstrap(
                        a_df.loc[common, metric].values,
                        b_df.loc[common, metric].values,
                        a_df.loc[common, "donor_id"].values,
                        n_boot=2000,
                        seed=11,
                    )
                    boot_rows.append({
                        "scope": scope_name,
                        "clustering_head": head,
                        "comparator": comp,
                        "metric": metric,
                        "n_slices": int(len(common)),
                        "slice_mean_delta": float(np.mean(a_df.loc[common, metric].values - b_df.loc[common, metric].values)),
                        **res_b,
                    })
    pd.DataFrame(boot_rows).to_csv(out_dir / "phase3_paired_bootstrap.tsv", sep="\t", index=False)

    for head in ("leiden_estimated_k", "gmm_oracle_k"):
        print(f"\n=== TIER 2 HELDOUT VALIDATION (Br5595 + Br8100, 8 slices, {head}) ===")
        sub = t2_overall[t2_overall["clustering_head"] == head][
            ["method", "macro_f1", "ari", "thin_domain_mean_f1", "boundary_f1_hop1", "stavag_boundary_contrast", "stavag_boundary_auroc", "stavag_variance_r2", "embed_wall_seconds"]
        ].sort_values("macro_f1", ascending=False)
        print(sub.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    for head in ("leiden_estimated_k", "gmm_oracle_k"):
        print(f"\n=== ALL 4 REAL DONORS EQUAL-WEIGHTED (HBRC1 + Br5292 + Br5595 + Br8100, 13 slices, {head}) ===")
        sub = all_overall[all_overall["clustering_head"] == head][
            ["method", "macro_f1", "ari", "thin_domain_mean_f1", "boundary_f1_hop1", "stavag_boundary_contrast", "stavag_boundary_auroc", "stavag_variance_r2"]
        ].sort_values("macro_f1", ascending=False)
        print(sub.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
