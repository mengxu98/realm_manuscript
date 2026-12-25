import argparse
from pathlib import Path
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-tsv", required=True)
    parser.add_argument("--gpu-tsv", default=None)
    parser.add_argument("--diag-tsv", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df_cpu = pd.read_csv(args.cpu_tsv, sep="\t")
    frames = [df_cpu]
    if args.gpu_tsv and Path(args.gpu_tsv).is_file():
        frames.append(pd.read_csv(args.gpu_tsv, sep="\t"))
    df_all = pd.concat(frames, ignore_index=True)
    df_all.to_csv(out_dir / "phase1_all_raw.tsv", sep="\t", index=False)
    df_all.to_csv(out_dir / "phase1_all_raw_metrics.tsv", sep="\t", index=False)

    metric_cols = [
        "macro_f1",
        "balanced_accuracy",
        "ari",
        "ami",
        "thin_domain_mean_f1",
        "thin_domain_mean_iou",
        "boundary_f1_hop0",
        "boundary_f1_hop1",
        "frozen_ref_cross_boundary_ap",
        "frozen_ref_cross_boundary_ap_delta",
        "subspace_mean_cos2",
        "subspace_leakage_1m_cos2",
        "mcr2_delta_r",
        "embed_wall_seconds",
        "peak_gpu_mb",
    ]
    slice_summary = (
        df_all.groupby(["clustering_head", "dataset", "donor_id", "slice_id", "method"], as_index=False)[metric_cols]
        .mean()
    )
    slice_summary.to_csv(out_dir / "phase1_slice_means.tsv", sep="\t", index=False)

    donor_summary = (
        slice_summary.groupby(["clustering_head", "dataset", "method"], as_index=False)[metric_cols]
        .mean()
    )
    donor_summary.to_csv(out_dir / "phase1_dataset_summary.tsv", sep="\t", index=False)

    overall_equal = (
        donor_summary.groupby(["clustering_head", "method"], as_index=False)[metric_cols]
        .mean()
        .sort_values(["clustering_head", "macro_f1"], ascending=[True, False])
    )
    overall_equal.to_csv(out_dir / "phase1_overall_equal_dataset_summary.tsv", sep="\t", index=False)

    diag = pd.read_csv(args.diag_tsv, sep="\t")
    diag.to_csv(out_dir / "phase1_openloop_graph_diagnostics.tsv", sep="\t", index=False)

    for head in ("leiden_estimated_k", "gmm_oracle_k"):
        print(f"\n=== OVERALL EQUAL-DATASET SUMMARY ({head}) ===")
        sub = overall_equal[overall_equal["clustering_head"] == head][
            ["method", "macro_f1", "ari", "thin_domain_mean_f1", "boundary_f1_hop1", "frozen_ref_cross_boundary_ap_delta", "subspace_leakage_1m_cos2", "embed_wall_seconds"]
        ]
        print(sub.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== DATASET BREAKDOWN (gmm_oracle_k) ===")
    sub_ds = donor_summary[donor_summary["clustering_head"] == "gmm_oracle_k"][
        ["dataset", "method", "macro_f1", "ari", "thin_domain_mean_f1", "boundary_f1_hop1", "frozen_ref_cross_boundary_ap_delta", "embed_wall_seconds"]
    ].sort_values(["dataset", "macro_f1"], ascending=[True, False])
    print(sub_ds.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== DATASET BREAKDOWN (leiden_estimated_k) ===")
    sub_ds_l = donor_summary[donor_summary["clustering_head"] == "leiden_estimated_k"][
        ["dataset", "method", "macro_f1", "ari", "thin_domain_mean_f1", "boundary_f1_hop1", "frozen_ref_cross_boundary_ap_delta", "embed_wall_seconds"]
    ].sort_values(["dataset", "macro_f1"], ascending=[True, False])
    print(sub_ds_l.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== OPEN-LOOP STATIC GRAPH DIAGNOSTICS ===")
    print(diag[["dataset", "slice_id", "n_obs", "n_domains", "raw_spatial_cber", "raw_expr_cber", "coupled_rel_spectral_gap_at_K", "initial_commutator_kappa0"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
