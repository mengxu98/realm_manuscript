import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple
import random


METRICS = [
    "macro_f1",
    "micro_f1",
    "balanced_accuracy",
    "ari",
    "ami",
    "nmi",
    "thin_domain_mean_f1",
    "n_pred_clusters",
    "k_abs_error",
    "stavag_boundary_contrast",
    "stavag_adj_r2",
]


def _read_tsv(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _safe_float(v: object) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else float("nan")
    except Exception:
        return float("nan")


def _mean_finite(vals: List[float]) -> float:
    clean = [v for v in vals if math.isfinite(v)]
    return sum(clean) / len(clean) if clean else float("nan")


def _aggregate_donors(raw_rows: List[Dict[str, str]]) -> Dict[Tuple[str, str, str, str, str], Dict[str, float]]:
    by_slice: Dict[Tuple[str, str, str, str, str, str], List[Dict[str, str]]] = defaultdict(list)
    for r in raw_rows:
        key = (r["tier"], r["dataset"], r["donor_id"], r["slice_id"], r["clustering_head"], r["method"])
        by_slice[key].append(r)

    by_donor: Dict[Tuple[str, str, str, str, str], List[Dict[str, float]]] = defaultdict(list)
    for (tier, ds, don, sl, head, method), items in by_slice.items():
        sl_m = {m: _mean_finite([_safe_float(it.get(m, "nan")) for it in items]) for m in METRICS}
        by_donor[(tier, ds, don, head, method)].append(sl_m)

    donor_table: Dict[Tuple[str, str, str, str, str], Dict[str, float]] = {}
    for k, sl_list in by_donor.items():
        donor_table[k] = {m: _mean_finite([s[m] for s in sl_list]) for m in METRICS}
    return donor_table


def _summarize_subset(
    donor_table: Dict[Tuple[str, str, str, str, str], Dict[str, float]],
    filter_fn,
) -> Dict[Tuple[str, str], Dict[str, float]]:
    grouped: Dict[Tuple[str, str], List[Dict[str, float]]] = defaultdict(list)
    for (tier, ds, don, head, method), vals in donor_table.items():
        if filter_fn(tier, ds, don):
            grouped[(head, method)].append(vals)
    out: Dict[Tuple[str, str], Dict[str, float]] = {}
    for k, vlist in grouped.items():
        row = {m: _mean_finite([v[m] for v in vlist]) for m in METRICS}
        row["n_donors"] = float(len(vlist))
        out[k] = row
    return out


def _paired_bootstrap(
    donor_table: Dict[Tuple[str, str, str, str, str], Dict[str, float]],
    filter_fn,
    head: str,
    metric: str,
    m_a: str,
    m_b: str,
    n_boot: int = 2000,
    seed: int = 11,
) -> Tuple[float, float, float, int]:
    vals_a: Dict[str, float] = {}
    vals_b: Dict[str, float] = {}
    for (tier, ds, don, hd, method), vals in donor_table.items():
        if hd != head or not filter_fn(tier, ds, don):
            continue
        if method == m_a:
            vals_a[don] = vals[metric]
        elif method == m_b:
            vals_b[don] = vals[metric]
    common = sorted(set(vals_a.keys()) & set(vals_b.keys()))
    diffs = [vals_a[d] - vals_b[d] for d in common if math.isfinite(vals_a[d]) and math.isfinite(vals_b[d])]
    n = len(diffs)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), 0
    rng = random.Random(seed)
    boots: List[float] = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boots.append(s)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return sum(diffs) / n, lo, hi, n


def _write_table(path: Path, summary: Dict[Tuple[str, str], Dict[str, float]]) -> None:
    cols = ["clustering_head", "method", "n_donors"] + METRICS
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t")
        w.writeheader()
        for (head, method) in sorted(summary.keys(), key=lambda x: (x[0], -summary[x]["macro_f1"] if math.isfinite(summary[x]["macro_f1"]) else 1e9)):
            row = {"clustering_head": head, "method": method}
            for c in cols[2:]:
                row[c] = f"{summary[(head, method)][c]:.6f}"
            w.writerow(row)


def _print_subset(title: str, summary: Dict[Tuple[str, str], Dict[str, float]]) -> None:
    for hd in ("leiden_matched_k", "kmeans_oracle_k", "gmm_oracle_k", "leiden_estimated_k"):
        items = [(m, v) for (h, m), v in summary.items() if h == hd]
        if not items:
            continue
        items.sort(key=lambda kv: kv[1]["macro_f1"] if math.isfinite(kv[1]["macro_f1"]) else -1.0, reverse=True)
        n_d = int(items[0][1]["n_donors"])
        print(f"\n=== {title} (n_donors={n_d}) | {hd} ===")
        print(f"{'method':22s} {'macF1':>7s} {'micF1':>7s} {'ARI':>7s} {'NMI':>7s} {'thinF1':>7s} {'k_pred':>7s} {'st_con':>7s} {'st_ar2':>7s}")
        for m, v in items:
            print(
                f"{m:22s} {v['macro_f1']:7.4f} {v['micro_f1']:7.4f} {v['ari']:7.4f} {v['nmi']:7.4f} "
                f"{v['thin_domain_mean_f1']:7.4f} {v['n_pred_clusters']:7.2f} {v['stavag_boundary_contrast']:7.4f} {v['stavag_adj_r2']:7.4f}"
            )


def main() -> None:
    root = Path(__file__).resolve().parents[3] / "results"
    out_dir = root / "phase35_master"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_spatial: List[Dict[str, str]] = []
    raw_spatial.extend(_read_tsv(root / "phase35_deconfound" / "phase35_deconfound_spatial_raw.tsv"))
    raw_spatial.extend(_read_tsv(root / "phase35_her2st_blind" / "her2st_blind_cpu_raw.tsv"))
    cal_all = _read_tsv(root / "phase35_calibrated" / "a4_calibrated_all_raw.tsv")
    cal_a1 = _read_tsv(root / "phase35_calibrated" / "a1_calibrated_all_raw.tsv")
    raw_spatial.extend([r for r in cal_all if r["dataset"] in ("hbrc1_visium", "maynard_dlpfc", "her2st_breast_cancer")])
    raw_spatial.extend([r for r in cal_a1 if r["dataset"] in ("hbrc1_visium", "maynard_dlpfc", "her2st_breast_cancer")])
    raw_spatial.extend(_read_tsv(root / "phase35_dl_gpu" / "phase35_dl_gpu_raw.tsv"))

    donor_table = _aggregate_donors(raw_spatial)

    subsets = [
        ("tier2_all10_blind", lambda t, d, don: t == "tier2_heldout_validation"),
        ("tier2_her2st8_blind", lambda t, d, don: d == "her2st_breast_cancer"),
        ("tier2_dlpfc2_blind", lambda t, d, don: t == "tier2_heldout_validation" and d == "maynard_dlpfc"),
        ("complex_noncontig9", lambda t, d, don: d in ("hbrc1_visium", "her2st_breast_cancer")),
        ("all12_real_donors", lambda t, d, don: d in ("hbrc1_visium", "maynard_dlpfc", "her2st_breast_cancer")),
    ]

    for tag, fn in subsets:
        summ = _summarize_subset(donor_table, fn)
        _write_table(out_dir / f"master_{tag}.tsv", summ)
        if tag in ("tier2_all10_blind", "tier2_her2st8_blind", "tier2_dlpfc2_blind", "all12_real_donors"):
            _print_subset(tag.upper(), summ)

    ci_path = out_dir / "master_bootstrap_ci.tsv"
    with ci_path.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["subset", "head", "metric", "method_a", "method_b", "mean_diff", "ci_lo", "ci_hi", "n_donors"],
            delimiter="\t",
        )
        w.writeheader()
        for tag, fn in subsets:
            if tag not in ("tier2_all10_blind", "tier2_her2st8_blind", "complex_noncontig9", "all12_real_donors"):
                continue
            for hd in ("leiden_matched_k", "kmeans_oracle_k", "gmm_oracle_k", "leiden_estimated_k"):
                for comp in ("A0_OpenLoop", "A1_Calibrated", "A1_EdgeOnly", "GraphPCA", "BANKSY", "STAGATE_GPU", "GraphST_GPU", "Spectral_Coupled"):
                    for metric in ("macro_f1", "ari", "nmi"):
                        md, lo, hi, n_d = _paired_bootstrap(donor_table, fn, hd, metric, "A4_Calibrated", comp)
                        w.writerow({
                            "subset": tag,
                            "head": hd,
                            "metric": metric,
                            "method_a": "A4_Calibrated",
                            "method_b": comp,
                            "mean_diff": f"{md:.6f}",
                            "ci_lo": f"{lo:.6f}",
                            "ci_hi": f"{hi:.6f}",
                            "n_donors": n_d,
                        })

    sc_rows = _read_tsv(root / "phase35_deconfound" / "phase35_deconfound_scrna_raw.tsv")
    sc_rows.extend([r for r in cal_all if r["dataset"] == "paul15_scrna"])
    sc_rows.extend([r for r in cal_a1 if r["dataset"] == "paul15_scrna"])
    sc_grp: Dict[Tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
    for r in sc_rows:
        sc_grp[(r["clustering_head"], r["method"])].append(r)
    sc_out = out_dir / "master_scrna_paul15.tsv"
    with sc_out.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["clustering_head", "method", "macro_f1", "micro_f1", "ari", "ami", "nmi", "thin_domain_mean_f1", "n_pred_clusters"],
            delimiter="\t",
        )
        w.writeheader()
        for hd in ("leiden_matched_k", "kmeans_oracle_k", "gmm_oracle_k", "leiden_estimated_k"):
            items = []
            for (h, m), rs in sc_grp.items():
                if h != hd:
                    continue
                row = {
                    "clustering_head": h,
                    "method": m,
                    "macro_f1": _mean_finite([_safe_float(x["macro_f1"]) for x in rs]),
                    "micro_f1": _mean_finite([_safe_float(x["micro_f1"]) for x in rs]),
                    "ari": _mean_finite([_safe_float(x["ari"]) for x in rs]),
                    "ami": _mean_finite([_safe_float(x["ami"]) for x in rs]),
                    "nmi": _mean_finite([_safe_float(x["nmi"]) for x in rs]),
                    "thin_domain_mean_f1": _mean_finite([_safe_float(x["thin_domain_mean_f1"]) for x in rs]),
                    "n_pred_clusters": _mean_finite([_safe_float(x["n_pred_clusters"]) for x in rs]),
                }
                items.append(row)
            items.sort(key=lambda x: x["macro_f1"], reverse=True)
            print(f"\n=== PAUL15 scRNA (omega=0) | {hd} ===")
            print(f"{'method':22s} {'macF1':>7s} {'micF1':>7s} {'ARI':>7s} {'AMI':>7s} {'NMI':>7s} {'k_pred':>7s}")
            for it in items:
                w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in it.items()})
                print(
                    f"{it['method']:22s} {it['macro_f1']:7.4f} {it['micro_f1']:7.4f} "
                    f"{it['ari']:7.4f} {it['ami']:7.4f} {it['nmi']:7.4f} {it['n_pred_clusters']:7.2f}"
                )


if __name__ == "__main__":
    main()
