import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.spatial import Delaunay
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import umap
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "code" / "benchmarks"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.classical_manifold import (
    run_diffusion_maps,
    run_laplacian_eigenmaps,
    run_pca_baseline,
)
from baselines.spatial_linear import run_banksy, run_graphpca
from check_environment import feature_mask
from g5_protocol import fuzzy_graph, named_head
from eval.metrics import compute_classification_metrics
from eval.stavag_verification import evaluate_stavag_heldout_boundaries
import realm as realm_pkg
from sparse_graph import build_symmetric_knn_affinity


def _run_realm_dict(X: np.ndarray, coords=None, **kwargs) -> Dict[str, object]:
    res = realm_pkg.realm(X, coords=coords, **kwargs)
    return {
        "Z": res.embedding,
        "wall_seconds": float(res.wall_seconds),
        "total_cg_iters": int(res.total_cg_iters),
        "energy_monotone": bool(res.energy_monotone),
    }


def _knn_preservation(X_ref: np.ndarray, Z_emb: np.ndarray, k: int = 15) -> float:
    n = X_ref.shape[0]
    k_eff = min(k, n - 1)
    nn1 = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean").fit(X_ref)
    nn2 = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean").fit(Z_emb)
    i1 = nn1.kneighbors(X_ref, return_distance=False)[:, 1:]
    i2 = nn2.kneighbors(Z_emb, return_distance=False)[:, 1:]
    overlaps = [len(set(i1[i]).intersection(i2[i])) / float(k_eff) for i in range(n)]
    return float(np.mean(overlaps))


def _delaunay_adjacency_pruned(
    coords: np.ndarray, distance_percentile: float = 99.0
) -> sparse.csr_matrix:
    n = coords.shape[0]
    tri = Delaunay(coords)
    simplices = tri.simplices
    edges = np.vstack(
        [
            simplices[:, [0, 1]],
            simplices[:, [1, 2]],
            simplices[:, [2, 0]],
        ]
    )
    u = np.concatenate([edges[:, 0], edges[:, 1]])
    v = np.concatenate([edges[:, 1], edges[:, 0]])
    dists = np.linalg.norm(coords[u] - coords[v], axis=1)
    dist_mat = sparse.csr_matrix((dists, (u, v)), shape=(n, n))
    dist_mat.sum_duplicates()
    conn_mat = sparse.csr_matrix((np.ones_like(dists), (u, v)), shape=(n, n))
    conn_mat.sum_duplicates()
    conn_mat.data[:] = 1.0
    nz = dist_mat.data[dist_mat.data > 0]
    if nz.size > 0:
        thr = float(np.percentile(nz, distance_percentile))
        dist_coo = dist_mat.tocoo()
        km = dist_coo.data <= thr
        conn_mat = sparse.csr_matrix(
            (
                np.ones(int(np.sum(km)), dtype=np.float32),
                (dist_coo.row[km], dist_coo.col[km]),
            ),
            shape=(n, n),
        )
    conn_mat = conn_mat.astype(bool)
    conn_mat.setdiag(False)
    conn_mat.eliminate_zeros()
    return conn_mat.tocsr()


def _cellcharter_aggregate_neighbors(
    adj: sparse.csr_matrix, X: np.ndarray, n_layers: int = 3
) -> np.ndarray:
    adj_b = adj.astype(bool).tocsr()
    adj_b.setdiag(False)
    adj_b.eliminate_zeros()
    adj_hop = adj_b.copy()
    adj_visited = adj_b.copy().tolil()
    adj_visited.setdiag(True)
    adj_visited = adj_visited.tocsr()
    blocks = [X]
    for hop_i in range(1, n_layers + 1):
        if hop_i > 1:
            next_hop = (adj_hop @ adj_b).astype(bool)
            adj_hop = (next_hop > adj_visited).tocsr()
            adj_hop.eliminate_zeros()
            adj_visited = (adj_visited + adj_hop).astype(bool).tocsr()
        deg = np.asarray(adj_hop.sum(axis=1)).ravel().astype(np.float64)
        inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1e-12), 0.0)
        adj_norm = sparse.diags(inv_deg) @ adj_hop.astype(np.float64)
        blocks.append(adj_norm @ X)
    return np.hstack(blocks)


def _run_cellcharter_cpu(
    X: np.ndarray, coords: np.ndarray, seed: int
) -> Dict[str, object]:
    t0 = time.perf_counter()
    n_pca = min(20, X.shape[1], X.shape[0] - 1)
    X_pca = PCA(n_components=n_pca, random_state=int(seed)).fit_transform(X)
    adj = _delaunay_adjacency_pruned(coords, distance_percentile=99.0)
    Z_raw = _cellcharter_aggregate_neighbors(adj, X_pca, n_layers=3)
    Z = StandardScaler().fit_transform(Z_raw)
    return {
        "Z": np.asarray(Z, dtype=np.float64),
        "wall_seconds": float(time.perf_counter() - t0),
    }


def _run_scrna_cpu(method: str, X: np.ndarray, seed: int) -> Dict[str, object]:
    if method == "REALM":
        return _run_realm_dict(X, None, d=20, omega=0.0, seed=seed)
    if method == "REALM-EdgeBasis":
        return _run_realm_dict(X, None, d=20, omega=0.0, seed=seed, use_macro=False)
    if method == "REALM-Edge":
        return _run_realm_dict(
            X, None, d=20, omega=0.0, seed=seed, use_macro=False, update_basis=False
        )
    if method == "REALM-Macro":
        return _run_realm_dict(
            X, None, d=20, omega=0.0, seed=seed, update_edges=False, update_basis=False
        )
    if method == "REALM-Open":
        return _run_realm_dict(
            X,
            None,
            d=20,
            omega=0.0,
            seed=seed,
            update_edges=False,
            update_basis=False,
            use_macro=False,
        )
    if method == "PCA":
        return run_pca_baseline(X, d=20, seed=seed)
    if method == "DiffMap_Expr":
        return run_diffusion_maps(X, None, k_expr=15, omega=0.0, d=20, seed=seed)
    if method == "LapEigen_Expr":
        return run_laplacian_eigenmaps(
            X, None, coupled=False, k_expr=15, omega=0.0, d=20, seed=seed
        )
    raise ValueError(f"Unknown scRNA method: {method}")


def prepare_and_run_pbmc3k(
    data_root: Path,
    out_dir: Path,
    thin_thr: float,
) -> None:
    raw_path = data_root / "raw" / "scanpy_cache" / "pbmc3k_raw.h5ad"
    proc_src = data_root.parent / "pbmc3k_processed.h5ad"
    proc_target = (
        data_root
        / "processed"
        / "tier3_locked_test_and_controls"
        / "pbmc3k_scrna_human.h5ad"
    )
    p_raw = ad.read_h5ad(raw_path)
    p_proc = (
        ad.read_h5ad(proc_src) if proc_src.is_file() else sc.datasets.pbmc3k_processed()
    )
    common = p_proc.obs_names.intersection(p_raw.obs_names)
    adata = p_raw[common].copy()
    adata.obs["domain"] = pd.Categorical(
        p_proc.obs.loc[common, "louvain"].astype(str).values
    )
    sc.pp.filter_genes(adata, min_cells=3)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=2000, flavor="seurat")
    adata.uns["n_hvg"] = int(np.sum(adata.var["highly_variable"].values))
    proc_target.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(proc_target)
    print(
        f"FROZEN_PBMC3K n_obs={adata.n_obs} n_vars={adata.n_vars} hvg={adata.uns['n_hvg']} K={adata.obs['domain'].nunique()}",
        flush=True,
    )

    hv = feature_mask(adata)
    X_sub = adata.X[:, hv]
    X_sc = (
        X_sub.toarray().astype(np.float64)
        if sparse.issparse(X_sub)
        else np.asarray(X_sub, dtype=np.float64)
    )
    y_sc = np.asarray(adata.obs["domain"].astype(str).values)
    doms = sorted(np.unique(y_sc).tolist())
    dmap = {d: i for i, d in enumerate(doms)}
    y_int = np.array([dmap[d] for d in y_sc], dtype=np.int64)
    n_sc = len(doms)

    methods = [
        "REALM",
        "REALM-EdgeBasis",
        "REALM-Edge",
        "REALM-Macro",
        "REALM-Open",
        "PCA",
        "DiffMap_Expr",
        "LapEigen_Expr",
    ]
    seeds = [11, 19, 29, 41, 53]
    heads = ("leiden_exact_k", "gmm_oracle_k", "kmeans_oracle_k", "leiden_estimated_k")
    rows: List[Dict[str, object]] = []
    geom_rows: List[Dict[str, object]] = []
    umaps_out: Dict[str, np.ndarray] = {"pbmc3k__y_true": y_int}
    umaps_meta: Dict[str, object] = {"pbmc3k__domains": doms}

    for method in methods:
        cand_um: List[Tuple[float, int, np.ndarray]] = []
        for seed in seeds:
            res = _run_scrna_cpu(method, X_sc, seed=seed)
            Z = res["Z"]
            wsec = float(res["wall_seconds"])
            tw = float(trustworthiness(X_sc, Z, n_neighbors=15))
            kp = _knn_preservation(X_sc, Z, k=15)
            geom_rows.append(
                {
                    "dataset": "pbmc3k_scrna",
                    "method": method,
                    "seed": seed,
                    "trustworthiness_15": tw,
                    "knn_preservation_15": kp,
                    "embed_wall_seconds": wsec,
                }
            )
            graph = fuzzy_graph(Z, seed=seed)
            for hmode in heads:
                y_pred, hmeta = named_head(Z, graph, hmode, n_sc, seed)
                k_found = int(hmeta["n_clusters_found"])
                if hmode in ("leiden_exact_k", "gmm_oracle_k", "kmeans_oracle_k"):
                    assert k_found == n_sc
                cm = compute_classification_metrics(
                    y_sc, y_pred, thin_fraction_threshold=thin_thr
                )
                rows.append(
                    {
                        "dataset": "pbmc3k_scrna",
                        "n_obs": int(adata.n_obs),
                        "n_true_clusters": n_sc,
                        "method": method,
                        "seed": seed,
                        "clustering_head": hmode,
                        "n_pred_clusters": k_found,
                        "k_abs_error": abs(k_found - n_sc),
                        "macro_f1": float(cm["macro_f1"]),
                        "micro_f1": float(cm["micro_f1"]),
                        "balanced_accuracy": float(cm["balanced_accuracy"]),
                        "ari": float(cm["ari"]),
                        "ami": float(cm["ami"]),
                        "nmi": float(cm["nmi"]),
                        "thin_domain_mean_f1": float(cm["thin_domain_mean_f1"]),
                        "embed_wall_seconds": wsec,
                    }
                )
                if hmode == "leiden_exact_k" and method in (
                    "CLARIM",
                    "CLARIM-Open",
                    "PCA",
                ):
                    cand_um.append((float(cm["ari"]), seed, Z))
        if cand_um:
            cand_um.sort(key=lambda x: x[0])
            med_ari, med_seed, med_Z = cand_um[len(cand_um) // 2]
            um = umap.UMAP(
                n_neighbors=15, min_dist=0.3, random_state=med_seed
            ).fit_transform(med_Z)
            umaps_out[f"pbmc3k__{method}__umap"] = um.astype(np.float32)
            umaps_meta[f"pbmc3k__{method}"] = {
                "med_seed": int(med_seed),
                "med_ari": float(med_ari),
            }

    df_p = pd.DataFrame(rows)
    df_g = pd.DataFrame(geom_rows)
    df_p.to_csv(out_dir / "pbmc3k_scrna_raw.tsv", sep="\t", index=False)
    df_g.to_csv(out_dir / "pbmc3k_scrna_geom.tsv", sep="\t", index=False)
    np.savez_compressed(out_dir / "pbmc3k_scrna_umap.npz", **umaps_out)
    (out_dir / "pbmc3k_scrna_meta.json").write_text(json.dumps(umaps_meta, indent=2))
    summ = df_p.groupby(["clustering_head", "method"], as_index=False)[
        ["macro_f1", "ari", "nmi", "balanced_accuracy", "embed_wall_seconds"]
    ].mean()
    summ.to_csv(out_dir / "pbmc3k_scrna_summary.tsv", sep="\t", index=False)
    print("\n=== PBMC3K SUMMARY (leiden_exact_k & gmm_oracle_k) ===", flush=True)
    print(
        summ[
            summ["clustering_head"].isin(["leiden_exact_k", "gmm_oracle_k"])
        ].to_string(index=False),
        flush=True,
    )
    print("\n=== PBMC3K GEOM ===", flush=True)
    print(
        df_g.groupby("method", as_index=False)[
            ["trustworthiness_15", "knn_preservation_15", "embed_wall_seconds"]
        ]
        .mean()
        .to_string(index=False),
        flush=True,
    )


def prepare_and_run_wholeslide_xenium(
    data_root: Path,
    out_dir: Path,
    thin_thr: float,
) -> None:
    raw_dir = data_root / "raw" / "xenium_breast"
    proc_dir = data_root / "processed" / "tier3_ext_xenium_breast"
    proc_dir.mkdir(parents=True, exist_ok=True)
    xl = pd.ExcelFile(raw_dir / "GSE243275_Barcode_Cell_Type_Matrices.xlsx")
    specs = [
        (
            "Xenium_Rep1_WS",
            "Xenium_FFPE_Human_Breast_Cancer_Rep1_cell_feature_matrix.h5",
            "Xenium_FFPE_Human_Breast_Cancer_Rep1_cells.csv.gz",
            "Xenium R1 Fig1-5 (supervised)",
        ),
        (
            "Xenium_Rep2_WS",
            "Xenium_FFPE_Human_Breast_Cancer_Rep2_cell_feature_matrix.h5",
            "Xenium_FFPE_Human_Breast_Cancer_Rep2_cells.csv.gz",
            "Xenium R2 Fig1-5 (supervised)",
        ),
    ]
    manifest: List[Dict[str, object]] = []
    built: List[Tuple[str, Path]] = []
    for tag, h5_name, cells_name, sheet_name in specs:
        target = proc_dir / f"{tag.lower()}.h5ad"
        adata = sc.read_10x_h5(raw_dir / h5_name)
        adata.var_names_make_unique()
        if "feature_types" in adata.var.columns:
            adata = adata[:, adata.var["feature_types"] == "Gene Expression"].copy()
        cells_df = pd.read_csv(raw_dir / cells_name)
        cells_df["cell_id_str"] = cells_df["cell_id"].astype(str)
        ann_df = xl.parse(sheet_name)
        ann_df["cell_id_str"] = ann_df["Barcode"].astype(str)
        merged = cells_df[["cell_id_str", "x_centroid", "y_centroid"]].merge(
            ann_df[["cell_id_str", "Cluster"]], on="cell_id_str", how="inner"
        )
        merged = merged[
            ~merged["Cluster"]
            .astype(str)
            .isin(["Unlabeled", "Not Plotted", "nan", "None"])
        ].copy()
        merged = merged[
            ~merged["Cluster"].astype(str).str.contains("Hybrid", na=False)
        ].copy()
        idx_map = {str(cid): i for i, cid in enumerate(adata.obs_names)}
        keep_rows = [i for i, cid in enumerate(merged["cell_id_str"]) if cid in idx_map]
        merged = merged.iloc[keep_rows].reset_index(drop=True)
        adata_idx = [idx_map[cid] for cid in merged["cell_id_str"]]
        adata = adata[adata_idx, :].copy()
        adata.obsm["spatial"] = merged[["x_centroid", "y_centroid"]].to_numpy(
            dtype=np.float64
        )
        adata.obs["domain"] = pd.Categorical(merged["Cluster"].astype(str).to_numpy())
        sc.pp.filter_cells(adata, min_counts=10)
        sc.pp.filter_genes(adata, min_cells=10)
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        X_mat = (
            adata.X.toarray().astype(np.float64)
            if sparse.issparse(adata.X)
            else np.asarray(adata.X, dtype=np.float64)
        )
        g_var = np.var(X_mat, axis=0)
        order = np.argsort(g_var)[::-1]
        n_g = adata.n_vars
        n_hvg = min(200, n_g // 2)
        hv = np.zeros(n_g, dtype=bool)
        hv[order[:n_hvg]] = True
        st = ~hv
        adata.var["highly_variable"] = hv
        adata.var["stavag_heldout"] = st
        adata.uns["n_hvg"] = int(np.sum(hv))
        adata.uns["n_stavag_heldout"] = int(np.sum(st))
        adata.write_h5ad(target)
        manifest.append(
            {
                "donor_id": tag,
                "slice_id": target.stem,
                "n_obs": int(adata.n_obs),
                "n_vars": int(adata.n_vars),
                "n_hvg": int(np.sum(hv)),
                "n_stavag_heldout": int(np.sum(st)),
                "n_domains": int(adata.obs["domain"].nunique()),
                "path": str(target),
            }
        )
        built.append((tag, target))
        print(
            f"FROZEN_WS {tag} n_obs={adata.n_obs} n_vars={adata.n_vars} hvg={int(np.sum(hv))} st={int(np.sum(st))} K={adata.obs['domain'].nunique()}",
            flush=True,
        )
    pd.DataFrame(manifest).to_csv(
        out_dir / "xenium_wholeslide_manifest.tsv", sep="\t", index=False
    )

    methods = ["CLARIM", "CLARIM-Open", "BANKSY", "GraphPCA", "CellCharter"]
    seeds = [11, 19, 29]
    heads = ("gmm_oracle_k", "kmeans_oracle_k", "leiden_exact_k", "leiden_estimated_k")
    rows: List[Dict[str, object]] = []

    for tag, h5p in built:
        adata = ad.read_h5ad(h5p)
        hv = feature_mask(adata)
        st_mask = feature_mask(adata, "stavag_heldout")
        assert not np.any(hv & st_mask)
        X_sub = adata.X[:, hv]
        X = (
            X_sub.toarray().astype(np.float64)
            if sparse.issparse(X_sub)
            else np.asarray(X_sub, dtype=np.float64)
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
        ref_adj = build_symmetric_knn_affinity(coords, k=6)

        for method in methods:
            for seed in seeds:
                if method in ("REALM", "CLARIM"):
                    res = _run_realm_dict(X, coords, d=20, seed=seed)
                elif method in ("REALM-Open", "CLARIM-Open"):
                    res = _run_realm_dict(
                        X,
                        coords,
                        d=20,
                        seed=seed,
                        update_edges=False,
                        update_basis=False,
                        use_macro=False,
                    )
                elif method == "BANKSY":
                    res = run_banksy(X, coords, lam_m=0.8, k_geom=15, d=20, seed=seed)
                elif method == "GraphPCA":
                    res = run_graphpca(X, coords, lam=2.0, k_spat=6, d=20, seed=seed)
                elif method == "CellCharter":
                    res = _run_cellcharter_cpu(X, coords, seed=seed)
                else:
                    raise ValueError(method)
                Z = res["Z"]
                wsec = float(res["wall_seconds"])
                rss_mb = float(
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
                )
                print(
                    f"EMBED_WS {tag} {method} seed={seed} n={adata.n_obs} wall={wsec:.2f}s rss={rss_mb:.1f}MB cg={res.get('total_cg_iters', 0)} mono={res.get('energy_monotone', True)}",
                    flush=True,
                )
                graph_start = time.perf_counter()
                graph = fuzzy_graph(Z, seed=seed)
                graph_s = time.perf_counter() - graph_start
                for hmode in heads:
                    t_c0 = time.perf_counter()
                    y_pred, hmeta = named_head(Z, graph, hmode, n_true, seed)
                    csec = float(time.perf_counter() - t_c0)
                    k_found = int(hmeta["n_clusters_found"])
                    if hmode != "leiden_estimated_k":
                        assert k_found == n_true
                    cm = compute_classification_metrics(
                        y_true, y_pred, thin_fraction_threshold=thin_thr
                    )
                    sm = evaluate_stavag_heldout_boundaries(X_st, y_pred, ref_adj)
                    rows.append(
                        {
                            "dataset": "xenium_human_breast_wholeslide",
                            "donor_id": tag,
                            "slice_id": h5p.stem,
                            "n_obs": int(adata.n_obs),
                            "n_true_clusters": n_true,
                            "method": method,
                            "seed": seed,
                            "clustering_head": hmode,
                            "n_pred_clusters": k_found,
                            "k_abs_error": abs(k_found - n_true),
                            "macro_f1": float(cm["macro_f1"]),
                            "micro_f1": float(cm["micro_f1"]),
                            "balanced_accuracy": float(cm["balanced_accuracy"]),
                            "ari": float(cm["ari"]),
                            "ami": float(cm["ami"]),
                            "nmi": float(cm["nmi"]),
                            "thin_domain_mean_f1": float(cm["thin_domain_mean_f1"]),
                            "stavag_boundary_contrast": float(
                                sm["stavag_boundary_contrast"]
                            ),
                            "stavag_adj_r2": float(sm["stavag_adj_r2"]),
                            "embed_wall_seconds": wsec,
                            "graph_wall_seconds": graph_s if "leiden" in hmode else 0.0,
                            "cluster_wall_seconds": csec,
                            "peak_rss_mb": rss_mb,
                            "total_cg_iters": int(res.get("total_cg_iters", 0)),
                            "max_cg_rel_residual": float(
                                res.get("max_cg_rel_residual", 0.0)
                            ),
                            "energy_monotone": bool(res.get("energy_monotone", True)),
                        }
                    )
                pd.DataFrame(rows).to_csv(
                    out_dir / "xenium_wholeslide_raw.tsv", sep="\t", index=False
                )

    df_ws = pd.DataFrame(rows)
    df_ws.to_csv(out_dir / "xenium_wholeslide_raw.tsv", sep="\t", index=False)
    summ = df_ws.groupby(["donor_id", "clustering_head", "method"], as_index=False)[
        [
            "macro_f1",
            "ari",
            "nmi",
            "thin_domain_mean_f1",
            "stavag_boundary_contrast",
            "stavag_adj_r2",
            "embed_wall_seconds",
            "peak_rss_mb",
        ]
    ].mean()
    summ.to_csv(out_dir / "xenium_wholeslide_summary.tsv", sep="\t", index=False)
    print("\n=== WHOLE-SLIDE XENIUM SUMMARY ===", flush=True)
    print(summ.to_string(index=False), flush=True)


def main() -> None:
    cfg = yaml.safe_load(
        (REPO_ROOT / "data" / "configs" / "benchmark_protocol.yaml").read_text()
    )
    thin_thr = float(cfg["metrics"]["thin_domain_fraction_threshold"])
    data_root = Path(os.environ.get("REALM_DATA_ROOT", "data"))
    out_dir = (
        Path(os.environ.get("REALM_OUT_DIR", str(REPO_ROOT / "results")))
        / "scrna_crossspecies"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    prepare_and_run_pbmc3k(data_root, out_dir, thin_thr)
    prepare_and_run_wholeslide_xenium(data_root, out_dir, thin_thr)
    print("SCRNA_WHOLESLIDE_DONE", flush=True)


if __name__ == "__main__":
    main()
