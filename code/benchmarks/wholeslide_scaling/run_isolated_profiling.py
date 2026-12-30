import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "code" / "benchmarks"))
for p in (REPO_ROOT / "code" / "methods", REPO_ROOT / "code" / "functions"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from sklearn.utils.extmath import randomized_svd
from check_environment import feature_mask
from g5_protocol import fuzzy_graph, named_head
from eval.metrics import compute_classification_metrics
from eval.stavag_verification import evaluate_stavag_heldout_boundaries
import realm as realm_pkg
from sparse_graph import build_symmetric_knn_affinity


def _run_realm_dict(X, coords=None, *, n_jobs=8, **kwargs) -> Dict[str, object]:
    res = realm_pkg.realm(
        X, coords=coords, cores=int(n_jobs), check_connectivity=True, **kwargs
    )
    return {
        "Z": res.embedding,
        "wall_seconds": float(res.wall_seconds),
        "total_cg_iters": int(res.total_cg_iters),
        "max_cg_rel_residual": float(res.max_cg_rel_residual),
        "energy_monotone": bool(res.energy_monotone),
        "cg_converged": bool(res.cg_converged),
        "n_components_init": int(res.n_components_init),
        "n_components_final": int(res.n_components_final),
        "openmp_threads": int(res.openmp_threads),
    }


def _make_synth(
    n_spots: int, n_genes: int = 2000, n_domains: int = 10, seed: int = 11
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    side = int(np.ceil(np.sqrt(n_spots)))
    gx, gy = np.meshgrid(np.linspace(0.0, 1.0, side), np.linspace(0.0, 1.0, side))
    coords = np.column_stack([gx.ravel(), gy.ravel()])[:n_spots]
    angle = np.arctan2(coords[:, 1] - 0.5, coords[:, 0] - 0.5)
    radius = np.hypot(coords[:, 0] - 0.5, coords[:, 1] - 0.5)
    y = np.floor(((angle + np.pi) / (2.0 * np.pi)) * (n_domains // 2)).astype(
        np.int64
    ) % (n_domains // 2)
    y = y + (radius > 0.32).astype(np.int64) * (n_domains // 2)
    U_low = rng.normal(0.0, 0.25, size=(n_spots, 20)).astype(np.float32)
    centers = rng.normal(0.0, 1.8, size=(n_domains, 20)).astype(np.float32)
    U_low += centers[y]
    W_load = rng.normal(0.0, 1.0 / np.sqrt(20.0), size=(20, n_genes)).astype(np.float32)
    X = np.empty((n_spots, n_genes), dtype=np.float32)
    blk = 8192
    for i0 in range(0, n_spots, blk):
        i1 = min(n_spots, i0 + blk)
        X[i0:i1] = U_low[i0:i1] @ W_load
        X[i0:i1] += rng.normal(0.0, 0.4, size=(i1 - i0, n_genes)).astype(np.float32)
    return X, coords


def _worker_scale(n_spots: int, n_genes: int) -> Dict[str, object]:
    X, coords = _make_synth(n_spots, n_genes=n_genes, seed=11)
    pre_rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
    res = _run_realm_dict(X, coords, seed=11, n_jobs=8, copy_x=False)
    rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
    return {
        "n_spots": int(n_spots),
        "n_genes": int(n_genes),
        "cpp_wall_s": float(res["wall_seconds"]),
        "pre_embed_rss_mb": pre_rss_mb,
        "peak_rss_mb": rss_mb,
        "total_cg_iters": int(res["total_cg_iters"]),
        "max_cg_rel_res": float(res["max_cg_rel_residual"]),
        "energy_monotone": bool(res["energy_monotone"]),
        "cg_converged": bool(res["cg_converged"]),
        "n_components_init": int(res["n_components_init"]),
        "n_components_final": int(res["n_components_final"]),
    }


def _worker_cohort(name: str, h5_path: str, is_spatial: bool) -> Dict[str, object]:
    adata = ad.read_h5ad(h5_path)
    hv = feature_mask(adata)
    X_sub = adata.X[:, hv]
    X = (
        X_sub.toarray().astype(np.float32)
        if sparse.issparse(X_sub)
        else np.asarray(X_sub, dtype=np.float32)
    )
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64) if is_spatial else None
    n_obs, n_hvg = int(X.shape[0]), int(X.shape[1])
    del adata, X_sub
    res = _run_realm_dict(
        X, coords, omega=(0.6 if is_spatial else 0.0), seed=11, n_jobs=8
    )
    rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
    return {
        "cohort": name,
        "n_obs": n_obs,
        "n_hvg": n_hvg,
        "cpp_wall_s": float(res["wall_seconds"]),
        "peak_rss_mb": rss_mb,
        "total_cg_iters": int(res["total_cg_iters"]),
        "max_cg_rel_res": float(res["max_cg_rel_residual"]),
        "energy_monotone": bool(res["energy_monotone"]),
        "cg_converged": bool(res["cg_converged"]),
    }


def _worker_wholeslide(
    tag: str, h5_path: str, variant: str, seed: int
) -> List[Dict[str, object]]:
    adata = ad.read_h5ad(h5_path)
    hv = feature_mask(adata)
    st_mask = feature_mask(adata, "stavag_heldout")
    X_sub = adata.X[:, hv]
    X = (
        X_sub.toarray().astype(np.float32)
        if sparse.issparse(X_sub)
        else np.asarray(X_sub, dtype=np.float32)
    )
    X_st_sub = adata.X[:, st_mask]
    X_st = (
        X_st_sub.toarray().astype(np.float64)
        if sparse.issparse(X_st_sub)
        else np.asarray(X_st_sub, dtype=np.float64)
    )
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    y_true = np.asarray(adata.obs["domain"].astype(str).values)
    n_true = int(len(np.unique(y_true)))
    n_obs, n_hvg = int(X.shape[0]), int(X.shape[1])
    del adata, X_sub, X_st_sub

    is_open = variant in ("REALM-Open", "CLARIM-Open")
    res = _run_realm_dict(
        X,
        coords,
        seed=seed,
        n_jobs=8,
        update_edges=(not is_open),
        update_basis=(not is_open),
        use_macro=(not is_open),
    )
    embed_rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
    Z = res["Z"]
    ref_adj = build_symmetric_knn_affinity(coords, k=6)
    rows: List[Dict[str, object]] = []
    graph_start = time.perf_counter()
    graph = fuzzy_graph(Z, seed=seed)
    graph_s = time.perf_counter() - graph_start
    for hmode in (
        "leiden_estimated_k",
        "leiden_exact_k",
        "kmeans_oracle_k",
        "gmm_oracle_k",
    ):
        tc0 = time.perf_counter()
        yp, hmeta = named_head(Z, graph, hmode, n_true, seed)
        csec = float(time.perf_counter() - tc0)
        cm = compute_classification_metrics(y_true, yp, thin_fraction_threshold=0.12)
        sm = evaluate_stavag_heldout_boundaries(X_st, yp, ref_adj)
        rows.append(
            {
                "cohort": tag,
                "n_obs": n_obs,
                "n_hvg": n_hvg,
                "method": variant,
                "seed": seed,
                "clustering_head": hmode,
                "post_action": str(hmeta.get("post_action", "none")),
                "n_pred_clusters": int(hmeta["n_clusters_found"]),
                "macro_f1": float(cm["macro_f1"]),
                "micro_f1": float(cm["micro_f1"]),
                "ari": float(cm["ari"]),
                "nmi": float(cm["nmi"]),
                "thin_domain_mean_f1": float(cm["thin_domain_mean_f1"]),
                "stavag_boundary_contrast": float(sm["stavag_boundary_contrast"]),
                "stavag_adj_r2": float(sm["stavag_adj_r2"]),
                "embed_wall_s": float(res["wall_seconds"]),
                "graph_wall_s": graph_s if "leiden" in hmode else 0.0,
                "cluster_wall_s": csec,
                "embed_peak_rss_mb": embed_rss_mb,
                "total_cg_iters": int(res["total_cg_iters"]),
                "max_cg_rel_res": float(res["max_cg_rel_residual"]),
                "energy_monotone": bool(res["energy_monotone"]),
                "cg_converged": bool(res["cg_converged"]),
                "edge_accept_rate": res.get("edge_accept_rate"),
                "global_rejects": res.get("global_rejects"),
            }
        )
    return rows


def _worker_threads(name: str, h5_path: str, n_jobs: int) -> Dict[str, object]:
    adata = ad.read_h5ad(h5_path)
    hv = feature_mask(adata)
    X_sub = adata.X[:, hv]
    X = (
        X_sub.toarray().astype(np.float32)
        if sparse.issparse(X_sub)
        else np.asarray(X_sub, dtype=np.float32)
    )
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    n_obs, n_hvg = int(X.shape[0]), int(X.shape[1])
    del adata, X_sub
    res = _run_realm_dict(X, coords, omega=0.6, seed=11, n_jobs=n_jobs)
    rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
    return {
        "cohort": name,
        "n_obs": n_obs,
        "n_hvg": n_hvg,
        "n_jobs": int(n_jobs),
        "openmp_threads": int(res["openmp_threads"]),
        "cpp_wall_s": float(res["wall_seconds"]),
        "peak_rss_mb": rss_mb,
        "energy_monotone": bool(res["energy_monotone"]),
        "cg_converged": bool(res["cg_converged"]),
    }


def _worker_graph_coverage(
    name: str, h5_path: str, k_eff: int = 15, n_sample: int = 2000
) -> Dict[str, object]:
    adata = ad.read_h5ad(h5_path)
    hv = feature_mask(adata)
    X_sub = adata.X[:, hv]
    n, g = X_sub.shape
    if n <= k_eff or not g:
        raise ValueError("Insufficient observations or features for graph coverage")
    if sparse.issparse(X_sub):
        if n * g * 4 > 256 * 1024**2:
            raise ValueError("Selected PCA input exceeds the 256 MiB dense budget")
        X = X_sub.astype(np.float32, copy=False).toarray(order="C")
    else:
        X = np.array(X_sub, dtype=np.float32, order="C", copy=True)
    del adata, X_sub
    X -= X.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = np.sqrt(np.einsum("ij,ij->", X, X, dtype=np.float64) / n) + 1e-12
    X *= np.float32(1.0 / scale)
    d_pca = min(30, n - 1, g)
    u0, s0, _ = randomized_svd(X, n_components=d_pca, n_iter=4, random_state=11)
    del X
    Z_pca = np.ascontiguousarray(u0 * s0[None, :], dtype=np.float64)
    t0 = time.perf_counter()
    graph = realm_pkg.build_local_affinity_graph(Z_pca, k=k_eff, seed=11, cores=8)
    graph_s = time.perf_counter() - t0
    rng = np.random.default_rng(11)
    q_ids = rng.choice(n, size=min(n_sample, n), replace=False)
    norms2 = np.einsum("ij,ij->i", Z_pca, Z_pca)
    hits = 0
    block = max(1, min(256, (64 * 1024**2) // (8 * n)))
    for q0 in range(0, len(q_ids), block):
        qb = q_ids[q0 : q0 + block]
        d2 = Z_pca[qb] @ Z_pca.T
        d2 *= -2.0
        d2 += norms2[qb, None]
        d2 += norms2[None, :]
        for row_i, gi in enumerate(qb):
            d2[row_i, gi] = np.inf
            ex = np.argpartition(d2[row_i], k_eff)[:k_eff]
            neighbors = graph.indices[graph.indptr[gi] : graph.indptr[gi + 1]]
            hits += len(set(ex).intersection(neighbors))
    coverage = float(hits / (len(q_ids) * k_eff))
    return {
        "cohort": name,
        "n_obs": int(n),
        "d_pca": int(d_pca),
        "k_eff": int(k_eff),
        "n_queries": int(len(q_ids)),
        "graph_wall_s": graph_s,
        "coverage_at_k": coverage,
    }


def _run_isolated(cmd_args: List[str], threads: int = 8) -> object:
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(threads)
    env["OPENBLAS_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve())] + cmd_args,
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    for line in reversed(proc.stdout.strip().splitlines()):
        if line.startswith("JSON_OUT:"):
            return json.loads(line[len("JSON_OUT:") :])
    raise RuntimeError(f"Missing JSON_OUT:\n{proc.stdout}\n{proc.stderr}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=[
            "orchestrate",
            "scale",
            "cohort",
            "wholeslide",
            "threads",
            "graph_coverage",
        ],
        default="orchestrate",
    )
    parser.add_argument("--n-spots", type=int, default=5000)
    parser.add_argument("--n-genes", type=int, default=2000)
    parser.add_argument("--name", default="")
    parser.add_argument("--h5-path", default="")
    parser.add_argument("--is-spatial", type=int, default=1)
    parser.add_argument("--variant", default="CLARIM")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()

    if args.mode == "scale":
        print(
            "JSON_OUT:" + json.dumps(_worker_scale(args.n_spots, args.n_genes)),
            flush=True,
        )
        return
    if args.mode == "cohort":
        print(
            "JSON_OUT:"
            + json.dumps(
                _worker_cohort(args.name, args.h5_path, bool(args.is_spatial))
            ),
            flush=True,
        )
        return
    if args.mode == "wholeslide":
        print(
            "JSON_OUT:"
            + json.dumps(
                _worker_wholeslide(args.name, args.h5_path, args.variant, args.seed)
            ),
            flush=True,
        )
        return
    if args.mode == "threads":
        print(
            "JSON_OUT:"
            + json.dumps(_worker_threads(args.name, args.h5_path, args.n_jobs)),
            flush=True,
        )
        return
    if args.mode == "graph_coverage":
        print(
            "JSON_OUT:" + json.dumps(_worker_graph_coverage(args.name, args.h5_path)),
            flush=True,
        )
        return

    data_root = Path(os.environ.get("REALM_DATA_ROOT", "data"))
    proc = data_root / "processed"
    out_dir = Path(os.environ.get("REALM_OUT_DIR", "results/benchmark_runs"))
    out_dir.mkdir(parents=True, exist_ok=True)

    scale_rows = []
    for n_spots in (5000, 20000, 50000, 100000, 200000):
        rec = _run_isolated(
            ["--mode", "scale", "--n-spots", str(n_spots), "--n-genes", "2000"]
        )
        scale_rows.append(rec)
        print(
            f"SCALE_ISO n={n_spots:6d} wall={rec['cpp_wall_s']:6.2f}s rss={rec['peak_rss_mb']:7.1f}MB cg={rec['total_cg_iters']} res={rec['max_cg_rel_res']:.2e} mono={rec['energy_monotone']}",
            flush=True,
        )
    df_sc = pd.DataFrame(scale_rows)
    df_sc.to_csv(out_dir / "isolated_scaling.tsv", sep="\t", index=False)
    slope = float(
        np.polyfit(
            np.log(df_sc["n_spots"].values), np.log(df_sc["cpp_wall_s"].values), 1
        )[0]
    )
    print(f"SCALING_SLOPE={slope:.4f}", flush=True)

    cohorts = [
        ("Melanoma_Thrane", proc / "tier3_ext_new_cohorts" / "melanoma_thrane.h5ad", 1),
        ("HER2_H1", proc / "tier2_ext_her2st" / "her2st_H1.h5ad", 1),
        (
            "STARmap_BY3",
            proc / "tier3_ext_crossplatform" / "starmap_mouse_visual_cortex_by3.h5ad",
            1,
        ),
        (
            "PBMC3k",
            proc / "tier3_locked_test_and_controls" / "pbmc3k_scrna_human.h5ad",
            0,
        ),
        (
            "Mouse_Brain_Ant1",
            proc / "tier3_ext_new_cohorts" / "mouse_brain_ant1.h5ad",
            1,
        ),
        (
            "DLPFC_151673",
            proc / "tier2_heldout_validation" / "maynard_dlpfc_151673.h5ad",
            1,
        ),
        ("HBRC1", proc / "tier1_dev" / "hbrc1_visium_blockA_sec1.h5ad", 1),
        (
            "Xenium_Rep1_ROI",
            proc / "tier3_ext_xenium_breast" / "xenium_rep1_tumor_roi.h5ad",
            1,
        ),
        (
            "Xenium_Rep2_ROI",
            proc / "tier3_ext_xenium_breast" / "xenium_rep2_tumor_roi.h5ad",
            1,
        ),
    ]
    coh_rows = []
    for cname, h5p, is_sp in cohorts:
        rec = _run_isolated(
            [
                "--mode",
                "cohort",
                "--name",
                cname,
                "--h5-path",
                str(h5p),
                "--is-spatial",
                str(is_sp),
            ]
        )
        coh_rows.append(rec)
        print(
            f"COHORT_ISO {cname:18s} n={rec['n_obs']:6d} wall={rec['cpp_wall_s']:5.2f}s rss={rec['peak_rss_mb']:6.1f}MB res={rec['max_cg_rel_res']:.2e}",
            flush=True,
        )
    pd.DataFrame(coh_rows).to_csv(
        out_dir / "isolated_cohorts.tsv", sep="\t", index=False
    )

    ws_rows = []
    for tag, fname in (
        ("Xenium_Rep1_WS", "xenium_rep1_ws.h5ad"),
        ("Xenium_Rep2_WS", "xenium_rep2_ws.h5ad"),
    ):
        for var in ("CLARIM", "CLARIM-Open"):
            for seed in (11, 19, 29):
                recs = _run_isolated(
                    [
                        "--mode",
                        "wholeslide",
                        "--name",
                        tag,
                        "--h5-path",
                        str(proc / "tier3_ext_xenium_breast" / fname),
                        "--variant",
                        var,
                        "--seed",
                        str(seed),
                    ]
                )
                ws_rows.extend(recs)
                r0 = recs[0]
                print(
                    f"WS_ISO {tag} {var:11s} seed={seed} emb={r0['embed_wall_s']:5.2f}s rss={r0['embed_peak_rss_mb']:6.1f}MB exL_f1={r0['macro_f1']:.4f} km_ari={recs[1]['ari']:.4f} gmm_f1={recs[2]['macro_f1']:.4f}",
                    flush=True,
                )
    pd.DataFrame(ws_rows).to_csv(
        out_dir / "isolated_wholeslide.tsv", sep="\t", index=False
    )

    th_rows = []
    rep1_h5 = str(proc / "tier3_ext_xenium_breast" / "xenium_rep1_ws.h5ad")
    for nj in (1, 2, 4, 8):
        rec = _run_isolated(
            [
                "--mode",
                "threads",
                "--name",
                "Xenium_Rep1_WS",
                "--h5-path",
                rep1_h5,
                "--n-jobs",
                str(nj),
            ],
            threads=nj,
        )
        th_rows.append(rec)
        print(
            f"THREAD_ISO Xenium_Rep1_WS n_jobs={nj} wall={rec['cpp_wall_s']:5.2f}s rss={rec['peak_rss_mb']:6.1f}MB",
            flush=True,
        )
    pd.DataFrame(th_rows).to_csv(out_dir / "thread_scaling.tsv", sep="\t", index=False)

    coverage_rows = []
    for tag, fname in (
        ("Xenium_Rep1_WS", "xenium_rep1_ws.h5ad"),
        ("Xenium_Rep2_WS", "xenium_rep2_ws.h5ad"),
    ):
        rec = _run_isolated(
            [
                "--mode",
                "graph_coverage",
                "--name",
                tag,
                "--h5-path",
                str(proc / "tier3_ext_xenium_breast" / fname),
            ]
        )
        coverage_rows.append(rec)
        print(
            f"GRAPH_COVERAGE {tag} n={rec['n_obs']} coverage@15={rec['coverage_at_k']:.4f} graph_s={rec['graph_wall_s']:.2f}s",
            flush=True,
        )
    pd.DataFrame(coverage_rows).to_csv(out_dir / "graph_coverage.tsv", sep="\t", index=False)
    print("ALL_ISOLATED_PROFILING_DONE", flush=True)


if __name__ == "__main__":
    main()
