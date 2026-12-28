import os, sys, time
from pathlib import Path
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = Path(os.environ.get("REALM_DATA_ROOT", REPO_ROOT / "data"))
OUT_ROOT = Path(
    os.environ.get("REALM_OUT_DIR", REPO_ROOT / "results" / "sensitivity_mechanistic")
)
for _p in (
    REPO_ROOT / "code" / "functions",
    REPO_ROOT / "code" / "benchmarks" / "final_validation",
    REPO_ROOT / "code" / "benchmarks" / "region_recovery",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from score import legacy, partitions, graph_edges, components, metrics
from solver import run_realm_diagnostic

SEEDS = (11, 19, 29, 41, 53)


def edge_quality(A, y):
    i, j = A.nonzero()
    w = A.data
    d = A.sum(axis=1).A1
    eff = float(np.mean((d * d) / np.maximum(A.multiply(A).sum(axis=1).A1, 1e-30)))
    cross = float(w[y[i] != y[j]].sum() / max(float(w.sum()), 1e-30))
    mask = i < j
    same = (y[i[mask]] == y[j[mask]]).astype(np.int32)
    wm = w[mask]
    auroc = float(roc_auc_score(same, wm)) if len(np.unique(same)) >= 2 else np.nan
    auprc = (
        float(average_precision_score(same, wm))
        if len(np.unique(same)) >= 2
        else np.nan
    )
    return dict(eff=eff, cross=cross, auroc=auroc, auprc=auprc)


DATASETS = [
    (
        "Xenium_ROI",
        "Xenium_Rep1",
        DATA_ROOT / "processed/tier3_ext_xenium_breast/xenium_rep1_tumor_roi.h5ad",
    ),
    (
        "Xenium_ROI",
        "Xenium_Rep2",
        DATA_ROOT / "processed/tier3_ext_xenium_breast/xenium_rep2_tumor_roi.h5ad",
    ),
    (
        "STARmap",
        "STARmap_BY3",
        DATA_ROOT
        / "processed/tier3_ext_crossplatform/starmap_mouse_visual_cortex_by3.h5ad",
    ),
    (
        "MouseBrain",
        "MouseBrain_Ant1",
        DATA_ROOT / "processed/tier3_ext_new_cohorts/mouse_brain_ant1.h5ad",
    ),
]

rows = []
t0 = time.time()
for cohort, sample, path in DATASETS:
    a = ad.read_h5ad(path)
    hv = np.asarray(a.var["highly_variable"].values, dtype=bool)
    x = a.X[:, hv]
    x = np.asarray(x.toarray() if sparse.issparse(x) else x, dtype=float, order="C")
    xy = np.array(a.obsm["spatial"], dtype=float)
    y = np.unique(a.obs["domain"].astype(str).values, return_inverse=True)[1]
    edges = graph_edges(xy)
    comp = components(y, edges)
    print(
        f"Running {cohort}/{sample} n={x.shape[0]} g={x.shape[1]} K={len(np.unique(y))}",
        flush=True,
    )
    for seed in SEEDS:
        full_res = run_realm_diagnostic(
            x,
            xy,
            seed=seed,
            n_jobs=4,
            max_iters=8,
            update_edges=True,
            update_basis=True,
            use_macro=True,
            subspace_rank=3,
            adaptive_rank=True,
            return_edge_history=False,
        )
        eq_full_e = edge_quality(full_res["Ae_final"], y)
        eq_full_s = edge_quality(full_res["As_final"], y)
        variants = [
            (
                "initial",
                dict(
                    max_iters=1, update_edges=False, update_basis=False, use_macro=False
                ),
            ),
            (
                "sharp_neff_conv",
                dict(
                    max_iters=100,
                    energy_tol=1e-8,
                    subspace_tol=1e-6,
                    update_edges=False,
                    update_basis=True,
                    use_macro=False,
                    single_cg_per_round=False,
                    sharpen_target=(eq_full_e["eff"], eq_full_s["eff"]),
                ),
            ),
            (
                "fixed_graph_conv",
                dict(
                    max_iters=100,
                    energy_tol=1e-8,
                    subspace_tol=1e-6,
                    update_edges=False,
                    update_basis=True,
                    use_macro=False,
                    single_cg_per_round=False,
                ),
            ),
            (
                "edge_basis",
                dict(
                    max_iters=8, update_edges=True, update_basis=True, use_macro=False
                ),
            ),
            (
                "centroid_r0",
                dict(
                    max_iters=8,
                    update_edges=True,
                    update_basis=True,
                    use_macro=True,
                    subspace_rank=0,
                    adaptive_rank=False,
                ),
            ),
            (
                "fixed_r3",
                dict(
                    max_iters=8,
                    update_edges=True,
                    update_basis=True,
                    use_macro=True,
                    subspace_rank=3,
                    adaptive_rank=False,
                ),
            ),
        ]
        res_map = {"full_adaptive": full_res}
        for vname, kw in variants:
            res_map[vname] = run_realm_diagnostic(x, xy, seed=seed, n_jobs=4, **kw)
        for vname, res in res_map.items():
            eq_e = edge_quality(res["Ae_final"], y)
            eq_s = edge_quality(res["As_final"], y)
            best_sil = -1e9
            best_m = None
            for r, pred, sil in partitions(res["Z"], seed, legacy):
                if sil > best_sil:
                    best_sil = sil
                    best_m = metrics(y, pred, edges, comp)
            rows.append(
                dict(
                    cohort=cohort,
                    sample=sample,
                    seed=seed,
                    method=vname,
                    eff_e=eq_e["eff"],
                    cross_e=eq_e["cross"],
                    auroc_e=eq_e["auroc"],
                    eff_s=eq_s["eff"],
                    cross_s=eq_s["cross"],
                    auroc_s=eq_s["auroc"],
                    **best_m,
                )
            )
    print(f"  done {sample} ({time.time() - t0:.1f}s)", flush=True)

df = pd.DataFrame(rows)
OUT_ROOT.mkdir(parents=True, exist_ok=True)
out = OUT_ROOT / "ext_mechanistic_raw.tsv"
df.to_csv(out, sep="\t", index=False, float_format="%.6g")
# Cohort summary: average across seeds per sample, then equal-weight across samples per cohort
s1 = df.groupby(["cohort", "sample", "method"], as_index=False)[
    ["eff_e", "cross_e", "auroc_e", "macro", "ari", "island_iou"]
].mean()
s2 = s1.groupby(["cohort", "method"], as_index=False)[
    ["eff_e", "cross_e", "auroc_e", "macro", "ari", "island_iou"]
].mean()
out_sum = OUT_ROOT / "ext_mechanistic_summary.tsv"
s2.to_csv(out_sum, sep="\t", index=False, float_format="%.6g")
print(s2.to_string(index=False))
