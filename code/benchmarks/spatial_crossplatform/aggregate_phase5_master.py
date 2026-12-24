import csv
from collections import defaultdict
from pathlib import Path
import random
from typing import Dict, List, Tuple


def _mean(xs: List[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else 0.0


def _pct(xs: List[float], p: float) -> float:
    s = sorted(xs)
    pos = (p / 100.0) * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def _read_tsv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _write_tsv(path: Path, fieldnames: List[str], rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _donor_equal_summary(rows: List[Dict[str, str]], subset_donors: set) -> List[Dict[str, object]]:
    metrics = [
        "macro_f1", "micro_f1", "balanced_accuracy", "ari", "ami", "nmi",
        "thin_domain_mean_f1", "n_pred_clusters", "k_abs_error",
        "stavag_boundary_contrast", "stavag_adj_r2", "embed_wall_seconds",
    ]
    by_hm_d: Dict[Tuple[str, str, str], List[Dict[str, str]]] = defaultdict(list)
    for r in rows:
        if r["donor_id"] in subset_donors:
            by_hm_d[(r["clustering_head"], r["method"], r["donor_id"])].append(r)

    by_hm: Dict[Tuple[str, str], List[Dict[str, float]]] = defaultdict(list)
    for (h, m, d), lst in by_hm_d.items():
        d_rec = {k: _mean([float(x[k]) for x in lst]) for k in metrics}
        by_hm[(h, m)].append(d_rec)

    out: List[Dict[str, object]] = []
    for (h, m), d_list in sorted(by_hm.items()):
        rec: Dict[str, object] = {"clustering_head": h, "method": m, "n_donors": len(d_list)}
        for k in metrics:
            rec[k] = _mean([x[k] for x in d_list])
        out.append(rec)
    out.sort(key=lambda r: (str(r["clustering_head"]), -float(r["macro_f1"])))
    return out


def _bootstrap_ci(rows: List[Dict[str, str]], subset_name: str, subset_donors: set, ref_method: str, baselines: List[str], n_boot: int = 2000, seed: int = 2026) -> List[Dict[str, object]]:
    rng = random.Random(seed)
    by_hmd: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    tmp: Dict[Tuple[str, str, str], List[Dict[str, str]]] = defaultdict(list)
    for r in rows:
        if r["donor_id"] in subset_donors:
            tmp[(r["clustering_head"], r["method"], r["donor_id"])].append(r)
    for k, lst in tmp.items():
        by_hmd[k] = {
            "macro_f1": _mean([float(x["macro_f1"]) for x in lst]),
            "ari": _mean([float(x["ari"]) for x in lst]),
            "nmi": _mean([float(x["nmi"]) for x in lst]),
            "stavag_adj_r2": _mean([float(x["stavag_adj_r2"]) for x in lst]),
        }

    donors = sorted(subset_donors)
    out: List[Dict[str, object]] = []
    for head in ("leiden_exact_k", "gmm_oracle_k", "kmeans_oracle_k", "leiden_estimated_k"):
        for base in baselines:
            for met in ("macro_f1", "ari", "nmi", "stavag_adj_r2"):
                diffs = []
                for d in donors:
                    if (head, ref_method, d) in by_hmd and (head, base, d) in by_hmd:
                        diffs.append(by_hmd[(head, ref_method, d)][met] - by_hmd[(head, base, d)][met])
                if len(diffs) < 2:
                    continue
                m = len(diffs)
                bmeans = [_mean([diffs[rng.randrange(m)] for _ in range(m)]) for _ in range(n_boot)]
                ci_lo = _pct(bmeans, 2.5)
                ci_hi = _pct(bmeans, 97.5)
                out.append({
                    "subset": subset_name,
                    "head": head,
                    "metric": met,
                    "method_a": ref_method,
                    "method_b": base,
                    "mean_diff": _mean(diffs),
                    "ci_lo": float(ci_lo),
                    "ci_hi": float(ci_hi),
                    "n_donors": m,
                })
    return out


def main() -> None:
    root = Path(__file__).resolve().parents[3] / "results"
    out_dir = root / "phase5_master"
    out_dir.mkdir(parents=True, exist_ok=True)

    sp_rows = _read_tsv(root / "phase5_p0" / "phase5_p0_spatial_cpu_raw.tsv")
    for fn in (
        "GraphST_Official_all_raw.tsv",
        "STAGATE_Official_all_raw.tsv",
        "SEDR_Official_all_raw.tsv",
        "CellCharter_all_raw.tsv",
    ):
        sp_rows.extend(_read_tsv(root / "phase5_gpu_official" / fn))

    her2_d = {f"HER2_{c}" for c in "ABCDEFGH"}
    dlpfc2_d = {"Br5595", "Br8100"}
    tier2_d = her2_d | dlpfc2_d
    all12_d = tier2_d | {"HBRC1", "Br5292"}
    noncontig9_d = her2_d | {"HBRC1"}
    starmap_d = {"STARmap_BY3"}

    fields = [
        "clustering_head", "method", "n_donors", "macro_f1", "micro_f1", "balanced_accuracy",
        "ari", "ami", "nmi", "thin_domain_mean_f1", "n_pred_clusters", "k_abs_error",
        "stavag_boundary_contrast", "stavag_adj_r2", "embed_wall_seconds",
    ]
    for name, dset in [
        ("master_tier2_all10_blind", tier2_d),
        ("master_tier2_her2st8_blind", her2_d),
        ("master_tier2_dlpfc2_blind", dlpfc2_d),
        ("master_all12_real_donors", all12_d),
        ("master_complex_noncontig9", noncontig9_d),
        ("master_starmap_blind", starmap_d),
    ]:
        _write_tsv(out_dir / f"{name}.tsv", fields, _donor_equal_summary(sp_rows, dset))

    xen_rows = _read_tsv(root / "phase5_xenium" / "xenium_blind_cpu_raw.tsv")
    for fn in (
        "GraphST_Official_xenium_only_raw.tsv",
        "STAGATE_Official_xenium_only_raw.tsv",
        "SEDR_Official_xenium_only_raw.tsv",
        "CellCharter_xenium_only_raw.tsv",
    ):
        xen_rows.extend(_read_tsv(root / "phase5_gpu_official" / fn))
    _write_tsv(out_dir / "master_xenium_breast_blind.tsv", fields, _donor_equal_summary(xen_rows, {"Xenium_Rep1", "Xenium_Rep2"}))

    baselines = [
        "CLARIM-EdgeBasis", "CLARIM-Edge", "CLARIM-Macro", "CLARIM-Open", "CLARIM-Raw",
        "GraphPCA", "BANKSY", "CellCharter", "SEDR_Official", "GraphST_Official", "STAGATE_Official",
        "Spectral_Coupled", "DenoiseRegraph_2Step",
    ]
    ci_rows: List[Dict[str, object]] = []
    for sname, dset in [
        ("tier2_all10_blind", tier2_d),
        ("tier2_her2st8_blind", her2_d),
        ("complex_noncontig9", noncontig9_d),
        ("all12_real_donors", all12_d),
    ]:
        ci_rows.extend(_bootstrap_ci(sp_rows, sname, dset, "CLARIM", baselines))
    _write_tsv(out_dir / "master_bootstrap_ci.tsv", ["subset", "head", "metric", "method_a", "method_b", "mean_diff", "ci_lo", "ci_hi", "n_donors"], ci_rows)

    sc_rows = _read_tsv(root / "phase5_p0" / "phase5_p0_scrna_raw.tsv")
    sc_geom = _read_tsv(root / "phase5_p0" / "phase5_p0_scrna_geom.tsv")
    g_by_m: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in sc_geom:
        g_by_m[r["method"]].append(r)
    sc_by_hm: Dict[Tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
    for r in sc_rows:
        sc_by_hm[(r["clustering_head"], r["method"])].append(r)
    sc_out: List[Dict[str, object]] = []
    for (h, m), lst in sorted(sc_by_hm.items()):
        gl = g_by_m.get(m, [])
        sc_out.append({
            "clustering_head": h,
            "method": m,
            "macro_f1": _mean([float(x["macro_f1"]) for x in lst]),
            "micro_f1": _mean([float(x["micro_f1"]) for x in lst]),
            "ari": _mean([float(x["ari"]) for x in lst]),
            "ami": _mean([float(x["ami"]) for x in lst]),
            "nmi": _mean([float(x["nmi"]) for x in lst]),
            "n_pred_clusters": _mean([float(x["n_pred_clusters"]) for x in lst]),
            "k_abs_error": _mean([float(x["k_abs_error"]) for x in lst]),
            "trustworthiness_15": _mean([float(x["trustworthiness_15"]) for x in gl]) if gl else 0.0,
            "knn_preservation_15": _mean([float(x["knn_preservation_15"]) for x in gl]) if gl else 0.0,
            "embed_wall_seconds": _mean([float(x["embed_wall_seconds"]) for x in lst]),
        })
    sc_out.sort(key=lambda r: (str(r["clustering_head"]), -float(r["ari"])))
    _write_tsv(out_dir / "master_scrna_paul15.tsv", list(sc_out[0].keys()), sc_out)

    print("AGGREGATED_PHASE5_MASTER_OK")


if __name__ == "__main__":
    main()
