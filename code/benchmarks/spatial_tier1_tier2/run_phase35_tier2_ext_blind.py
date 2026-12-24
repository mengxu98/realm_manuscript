import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
import yaml

from spatial_tier1_tier2.run_phase35_deconfound import _eval_slice_deconfound


def _donor_bootstrap_diff(
    dn_df: pd.DataFrame,
    head_mode: str,
    metric: str,
    m_a: str,
    m_b: str,
    n_boot: int = 2000,
    seed: int = 11,
) -> Dict[str, float]:
    sub = dn_df[dn_df["clustering_head"] == head_mode]
    piv = sub.pivot(index="donor_id", columns="method", values=metric)
    if m_a not in piv.columns or m_b not in piv.columns:
        return {"mean_diff": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n_donors": 0}
    diff = (piv[m_a] - piv[m_b]).dropna().values.astype(np.float64)
    n_d = len(diff)
    if n_d == 0:
        return {"mean_diff": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n_donors": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_d, size=(n_boot, n_d))
    boot_means = diff[idx].mean(axis=1)
    return {
        "mean_diff": float(np.mean(diff)),
        "ci_lo": float(np.quantile(boot_means, 0.025)),
        "ci_hi": float(np.quantile(boot_means, 0.975)),
        "n_donors": int(n_d),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ext-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--params-yaml", default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 19, 29, 41, 53])
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[3]
    cfg = yaml.safe_load((repo_root / "data" / "configs" / "benchmark_protocol.yaml").read_text())
    p_path = Path(args.params_yaml) if args.params_yaml else (repo_root / "data" / "configs" / "frozen_phase2_params.yaml")
    frozen = yaml.safe_load(p_path.read_text())
    frozen_params = dict(frozen["parameters"])
    thin_thr = float(cfg["metrics"]["thin_domain_fraction_threshold"])
    mcr2_eps2 = float(cfg["metrics"]["mcr2_eps2"])

    methods = [
        "A0_OpenLoop",
        "A1_EdgeOnly",
        "A2_MacroOnly",
        "A4_FullClosedLoop",
        "GraphPCA",
        "BANKSY",
        "Spectral_Coupled",
        "DenoiseRegraph_2Step",
        "AdaptiveSpectral_CLR",
    ]
    res_grid = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.6, 2.0]
    ext_paths = sorted(Path(args.ext_dir).glob("*.h5ad"))
    tasks = [(str(p), methods, frozen_params, args.seeds, thin_thr, mcr2_eps2, res_grid) for p in ext_paths]

    head_rows: List[Dict[str, object]] = []
    sweep_rows: List[Dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        for h_r, s_r in pool.map(_eval_slice_deconfound, tasks):
            head_rows.extend(h_r)
            sweep_rows.extend(s_r)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df_h = pd.DataFrame(head_rows)
    df_s = pd.DataFrame(sweep_rows)
    df_h.to_csv(out_dir / "her2st_blind_cpu_raw.tsv", sep="\t", index=False)
    df_s.to_csv(out_dir / "her2st_blind_leiden_sweep.tsv", sep="\t", index=False)

    mcols = [
        "macro_f1",
        "micro_f1",
        "balanced_accuracy",
        "ari",
        "ami",
        "nmi",
        "thin_domain_mean_f1",
        "boundary_f1_hop1",
        "n_pred_clusters",
        "k_abs_error",
        "stavag_boundary_contrast",
        "stavag_boundary_auroc",
        "stavag_adj_r2",
    ]
    sl_df = df_h.groupby(["tier", "clustering_head", "dataset", "donor_id", "slice_id", "method"], as_index=False)[mcols].mean()
    dn_df = sl_df.groupby(["tier", "clustering_head", "dataset", "donor_id", "method"], as_index=False)[mcols].mean()
    agg_df = dn_df.groupby(["clustering_head", "method"], as_index=False)[mcols].mean()

    dn_df.to_csv(out_dir / "her2st_blind_by_donor.tsv", sep="\t", index=False)
    agg_df.to_csv(out_dir / "her2st_blind_donor_equal.tsv", sep="\t", index=False)

    ci_rows: List[Dict[str, object]] = []
    for hd in ("leiden_matched_k", "kmeans_oracle_k", "gmm_oracle_k", "leiden_estimated_k"):
        for base in ("A0_OpenLoop", "A1_EdgeOnly", "GraphPCA", "BANKSY", "Spectral_Coupled"):
            for metric in ("macro_f1", "ari", "nmi"):
                st = _donor_bootstrap_diff(dn_df, hd, metric, "A4_FullClosedLoop", base)
                ci_rows.append({
                    "clustering_head": hd,
                    "metric": metric,
                    "comparator": base,
                    **st,
                })
    ci_df = pd.DataFrame(ci_rows)
    ci_df.to_csv(out_dir / "her2st_blind_bootstrap_ci.tsv", sep="\t", index=False)

    for hd in ("leiden_matched_k", "kmeans_oracle_k", "gmm_oracle_k", "leiden_estimated_k"):
        print(f"\n=== HER2st 8-DONOR BLIND TIER 2 EXT | {hd} ===")
        sub = agg_df[agg_df["clustering_head"] == hd][
            ["method", "macro_f1", "micro_f1", "ari", "nmi", "thin_domain_mean_f1", "n_pred_clusters", "stavag_boundary_contrast", "stavag_adj_r2"]
        ].sort_values("macro_f1", ascending=False)
        print(sub.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
