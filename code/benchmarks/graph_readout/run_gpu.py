import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
from pathlib import Path
import time
import warnings
import anndata as ad
import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from umap.umap_ import fuzzy_simplicial_set

warnings.filterwarnings("ignore")

SEEDS = (11, 19, 29, 41, 53)
AUTO_GRID = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2)
EXPECTED_ROWS_PER_SLICE = len(SEEDS) * (6 * 2 + 2)


def get_all_26_slices(data_root: Path):
    items = []
    items.append(
        (
            "hbrc1_visium_blockA_sec1",
            "HBRC1",
            "HBRC1",
            data_root / "tier1_dev" / "hbrc1_visium_blockA_sec1.h5ad",
        )
    )
    for sid in ("151507", "151508", "151509", "151510"):
        items.append(
            (
                f"maynard_dlpfc_{sid}",
                "DLPFC_cal",
                "Br5292",
                data_root / "tier1_dev" / f"maynard_dlpfc_{sid}.h5ad",
            )
        )
    for sid in ("151669", "151670", "151671", "151672"):
        items.append(
            (
                f"maynard_dlpfc_{sid}",
                "DLPFC_noncal",
                "Br5595",
                data_root / "tier2_heldout_validation" / f"maynard_dlpfc_{sid}.h5ad",
            )
        )
    for sid in ("151673", "151674", "151675", "151676"):
        items.append(
            (
                f"maynard_dlpfc_{sid}",
                "DLPFC_noncal",
                "Br8100",
                data_root / "tier2_heldout_validation" / f"maynard_dlpfc_{sid}.h5ad",
            )
        )
    for did, fname in [
        ("HER2_A", "her2st_A1.h5ad"),
        ("HER2_B", "her2st_B1.h5ad"),
        ("HER2_C", "her2st_C1.h5ad"),
        ("HER2_D", "her2st_D1.h5ad"),
        ("HER2_E", "her2st_E1.h5ad"),
        ("HER2_F", "her2st_F1.h5ad"),
        ("HER2_G", "her2st_G2.h5ad"),
        ("HER2_H", "her2st_H1.h5ad"),
    ]:
        items.append(
            (Path(fname).stem, "HER2st", did, data_root / "tier2_ext_her2st" / fname)
        )
    items.append(
        (
            "starmap_visual_cortex",
            "STARmap",
            "STARmap",
            data_root
            / "tier3_ext_crossplatform"
            / "starmap_mouse_visual_cortex_by3.h5ad",
        )
    )
    items.append(
        (
            "mouse_brain_ant1",
            "MouseBrain",
            "MouseBrain",
            data_root / "tier3_ext_new_cohorts" / "mouse_brain_ant1.h5ad",
        )
    )
    items.append(
        (
            "melanoma_thrane",
            "Melanoma",
            "Melanoma",
            data_root / "tier3_ext_new_cohorts" / "melanoma_thrane.h5ad",
        )
    )
    items.append(
        (
            "xenium_rep1_roi",
            "XeniumROI",
            "Xenium_Rep1",
            data_root / "tier3_ext_xenium_breast" / "xenium_rep1_tumor_roi.h5ad",
        )
    )
    items.append(
        (
            "xenium_rep2_roi",
            "XeniumROI",
            "Xenium_Rep2",
            data_root / "tier3_ext_xenium_breast" / "xenium_rep2_tumor_roi.h5ad",
        )
    )
    return items


def _extract_hvg_dense(adata_in: ad.AnnData) -> np.ndarray:
    hv = np.asarray(adata_in.var["highly_variable"].values, dtype=bool)
    X_sub = adata_in.X[:, hv]
    if sparse.issparse(X_sub):
        return X_sub.toarray().astype(np.float32)
    return np.asarray(X_sub, dtype=np.float32)


def _run_graphst(adata_in: ad.AnnData, seed: int, device):
    import torch
    from GraphST import GraphST as GraphSTModel

    torch.cuda.empty_cache()
    t0 = time.perf_counter()
    ad_work = adata_in.copy()
    if sparse.issparse(ad_work.X):
        ad_work.X = ad_work.X.astype(np.float32)
    else:
        ad_work.X = np.asarray(ad_work.X, dtype=np.float32)
    dtype_mode = "Slide" if ad_work.n_obs > 4800 else "10X"
    model = GraphSTModel.GraphST(
        ad_work, device=device, epochs=600, random_seed=int(seed), datatype=dtype_mode
    )
    ad_out = model.train()
    emb = np.asarray(ad_out.obsm["emb"], dtype=np.float64)
    n_comp = min(20, emb.shape[1], emb.shape[0] - 1)
    Z = PCA(n_components=n_comp, random_state=int(seed)).fit_transform(emb)
    torch.cuda.synchronize(device)
    return np.asarray(Z, dtype=np.float64), float(time.perf_counter() - t0)


def _run_stagate(adata_in: ad.AnnData, seed: int, device):
    import torch
    import STAGATE_pyG

    torch.cuda.empty_cache()
    t0 = time.perf_counter()
    hv = np.asarray(adata_in.var["highly_variable"].values, dtype=bool)
    ad_work = adata_in[:, hv].copy()
    if sparse.issparse(ad_work.X):
        ad_work.X = ad_work.X.astype(np.float32)
    else:
        ad_work.X = np.asarray(ad_work.X, dtype=np.float32)
    STAGATE_pyG.Cal_Spatial_Net(ad_work, k_cutoff=6, model="KNN", verbose=False)
    ad_out = STAGATE_pyG.train_STAGATE(
        ad_work,
        hidden_dims=[512, 30],
        n_epochs=1000,
        lr=0.001,
        weight_decay=1e-4,
        random_seed=int(seed),
        verbose=False,
        device=device,
    )
    Z = np.asarray(ad_out.obsm["STAGATE"], dtype=np.float64)
    torch.cuda.synchronize(device)
    return Z, float(time.perf_counter() - t0)


def _run_sedr(adata_in: ad.AnnData, seed: int, device):
    import torch
    import SEDR

    torch.cuda.empty_cache()
    t0 = time.perf_counter()
    SEDR.fix_seed(int(seed))
    X_hvg = _extract_hvg_dense(adata_in)
    n_pca = min(200, X_hvg.shape[1], X_hvg.shape[0] - 1)
    X_pca = (
        PCA(n_components=n_pca, random_state=int(seed))
        .fit_transform(X_hvg)
        .astype(np.float32)
    )
    ad_work = adata_in.copy()
    n_neigh = min(12, max(6, ad_work.n_obs - 2))
    graph_dict = SEDR.graph_construction(ad_work, n=n_neigh, mode="KNN")
    sedr_net = SEDR.Sedr(X_pca, graph_dict, mode="clustering", device=str(device))
    sedr_net.train_with_dec(N=1)
    Z, _, _, _ = sedr_net.process()
    torch.cuda.synchronize(device)
    return np.asarray(Z, dtype=np.float64), float(time.perf_counter() - t0)


def csr_to_igraph(A):
    u = sparse.triu(A, k=1).tocoo()
    g = ig.Graph(
        n=A.shape[0], edges=list(zip(u.row.tolist(), u.col.tolist())), directed=False
    )
    g.es["weight"] = u.data.astype(float).tolist()
    return g


def build_graphs_from_embedding(Z, seed=11, k=15):
    Z = np.asarray(Z, dtype=np.float64)
    n = Z.shape[0]
    k_eff = min(int(k), max(2, n - 1))
    nn = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean").fit(Z)
    dists, indices = nn.kneighbors(Z)
    d_nbr = dists[:, 1:]
    idx_nbr = indices[:, 1:]

    rows = np.repeat(np.arange(n, dtype=np.int64), k_eff)
    cols = idx_nbr.reshape(-1).astype(np.int64)
    d_flat = d_nbr.reshape(-1)
    valid = rows != cols
    r_v, c_v, d_v = rows[valid], cols[valid], d_flat[valid]

    sigma_glob = float(np.median(d_nbr)) + 1e-12
    w_glob = np.exp(-((d_v / sigma_glob) ** 2))

    pos = d_nbr[d_nbr > 0]
    g_med = max(float(np.median(pos)) if len(pos) > 0 else 1.0, 1e-8)
    k_loc = max(0, min(k_eff - 1, k_eff // 2))
    sigma_i = np.where(d_nbr[:, k_loc] > 1e-8, d_nbr[:, k_loc], g_med)
    denom = np.maximum(sigma_i[r_v] * sigma_i[c_v], 1e-16)
    w_loc = np.maximum(np.exp(-((d_v * d_v) / denom)), 1e-8)

    def _avg_union(weights):
        ew = {}
        for i, j, w in zip(r_v.tolist(), c_v.tolist(), weights.tolist()):
            key = (i, j) if i < j else (j, i)
            if key in ew:
                ew[key] = 0.5 * (ew[key] + w)
            else:
                ew[key] = w
        edges = list(ew.keys())
        g = ig.Graph(n=n, edges=edges, directed=False)
        g.es["weight"] = [ew[e] for e in edges]
        return g

    def _rownorm_sym(weights):
        A = sparse.csr_matrix((weights, (r_v, c_v)), shape=(n, n))
        A = (0.5 * (A + A.T)).tocsr()
        A.eliminate_zeros()
        rs = np.asarray(A.sum(axis=1)).ravel()
        inv = np.divide(1.0, rs, out=np.zeros_like(rs), where=rs > 1e-12)
        A = (sparse.diags(inv) @ A).tocsr()
        A = (0.5 * (A + A.T)).tocsr()
        A.data = np.maximum(A.data, 1e-8)
        return csr_to_igraph(A)

    g1 = _avg_union(w_glob)
    g2 = _avg_union(w_loc)
    g3 = _rownorm_sym(np.maximum(w_glob, 1e-8))
    g4 = _rownorm_sym(w_loc)

    fset, _, _ = fuzzy_simplicial_set(
        Z,
        n_neighbors=k_eff,
        random_state=np.random.RandomState(int(seed)),
        metric="euclidean",
        knn_indices=indices,
        knn_dists=dists,
    )
    fset = (0.5 * (fset + fset.T)).tocsr()
    fset.eliminate_zeros()
    g5 = csr_to_igraph(fset)

    g6 = _avg_union(np.ones_like(w_glob))

    return {
        "G1_global_avg": g1,
        "G2_locbw_avg": g2,
        "G3_global_rownorm": g3,
        "G4_locbw_rownorm": g4,
        "G5_umap_fuzzy": g5,
        "G6_unweighted": g6,
    }


def leiden_auto_unified(g, Z_ref, seed):
    Z_arr = np.asarray(Z_ref, dtype=np.float64)
    n = Z_arr.shape[0]
    sub = (
        np.random.default_rng(int(seed)).choice(n, 2000, replace=False)
        if n > 2000
        else np.arange(n)
    )
    best_labels = np.zeros(n, dtype=np.int64)
    best_score = -2.0
    best_res = float(AUTO_GRID[0])
    for res in AUTO_GRID:
        part = leidenalg.find_partition(
            g,
            leidenalg.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=float(res),
            seed=int(seed),
        )
        cand = np.asarray(part.membership, dtype=np.int64)
        n_u = len(np.unique(cand[sub]))
        score = (
            float(silhouette_score(Z_arr[sub], cand[sub], metric="cosine"))
            if (1 < n_u < len(sub))
            else -1.5
        )
        if score > best_score:
            best_score = score
            best_labels = cand
            best_res = float(res)
    return best_labels, best_res, best_score


def leiden_exact_unified(g, Z_ref, k_target, seed):
    Z_arr = np.asarray(Z_ref, dtype=np.float64)
    n = Z_arr.shape[0]
    target_k = min(int(k_target), n)
    lo_log, hi_log = -5.0, 1.0
    best_labels = np.zeros(n, dtype=np.int64)
    best_res = 0.5
    best_diff = 10**9
    for _ in range(24):
        mid_log = 0.5 * (lo_log + hi_log)
        mid = float(10.0**mid_log)
        part = leidenalg.find_partition(
            g,
            leidenalg.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=mid,
            seed=int(seed),
        )
        cand = np.asarray(part.membership, dtype=np.int64)
        k_found = int(len(np.unique(cand)))
        diff = abs(k_found - target_k)
        if diff < best_diff or (
            diff == best_diff
            and k_found >= target_k
            and int(len(np.unique(best_labels))) < target_k
        ):
            best_diff = diff
            best_labels = cand
            best_res = mid
        if k_found == target_k:
            break
        if k_found < target_k:
            lo_log = mid_log
        else:
            hi_log = mid_log
    raw_k = int(len(np.unique(best_labels)))
    post_action = "none"
    uniq = np.unique(best_labels)
    if len(uniq) > target_k:
        post_action = "ward_centroid_merge"
        centroids = np.vstack([np.mean(Z_arr[best_labels == u], axis=0) for u in uniq])
        agg = AgglomerativeClustering(n_clusters=target_k, linkage="ward").fit_predict(
            centroids
        )
        remap = {int(u): int(agg[i]) for i, u in enumerate(uniq)}
        best_labels = np.array([remap[int(v)] for v in best_labels], dtype=np.int64)
    elif len(uniq) < target_k:
        post_action = "kmeans_split"
        cur = best_labels.copy()
        while len(np.unique(cur)) < target_k:
            vals, cnts = np.unique(cur, return_counts=True)
            largest = vals[int(np.argmax(cnts))]
            idx = np.where(cur == largest)[0]
            if len(idx) < 2:
                break
            sub = KMeans(n_clusters=2, n_init=10, random_state=int(seed)).fit_predict(
                Z_arr[idx]
            )
            if np.all(sub == sub[0]):
                half = len(idx) // 2
                if half < 1:
                    break
                cur[idx[half:]] = int(np.max(cur)) + 1
            else:
                cur[idx[sub == 1]] = int(np.max(cur)) + 1
        best_labels = cur
    _, inv = np.unique(best_labels, return_inverse=True)
    return inv.astype(np.int64), post_action, best_res, raw_k


def score_partition(y, pred):
    _, p = np.unique(pred, return_inverse=True)
    n_true = int(y.max()) + 1
    n_pred = int(p.max()) + 1
    t = np.zeros((n_true, n_pred), dtype=np.int64)
    np.add.at(t, (y, p), 1)
    sizes = t.sum(1)
    col_sums = t.sum(0)
    a, b = linear_sum_assignment(-t.T)
    f = np.zeros(n_true, dtype=np.float64)
    f[b] = 2.0 * t[b, a] / (sizes[b] + col_sums[a])
    return dict(
        macro=float(f.mean()),
        ari=float(adjusted_rand_score(y, p)),
        nmi=float(normalized_mutual_info_score(y, p)),
        n_clusters=int(n_pred),
    )


def _eval_one_seed(sample, cohort, donor, seed, method, Z, y, k_target, embed_s):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    rows = []
    graphs = build_graphs_from_embedding(Z, seed=seed, k=15)
    for gname, g in graphs.items():
        p_au, r_au, s_au = leiden_auto_unified(g, Z, seed)
        ma = score_partition(y, p_au)
        rows.append(
            dict(
                sample=sample,
                cohort=cohort,
                donor=donor,
                seed=seed,
                method=method,
                graph=gname,
                protocol="auto_leiden",
                embed_s=embed_s,
                res=r_au,
                sil=s_au,
                post="none",
                raw_k=ma["n_clusters"],
                **ma,
            )
        )
        p_ex, post_ex, r_ex, raw_k = leiden_exact_unified(g, Z, k_target, seed)
        me = score_partition(y, p_ex)
        rows.append(
            dict(
                sample=sample,
                cohort=cohort,
                donor=donor,
                seed=seed,
                method=method,
                graph=gname,
                protocol="exact_leiden",
                embed_s=embed_s,
                res=r_ex,
                sil=np.nan,
                post=post_ex,
                raw_k=raw_k,
                **me,
            )
        )
    gmm_p = GaussianMixture(
        n_components=k_target,
        covariance_type="diag",
        n_init=5,
        reg_covar=1e-5,
        random_state=int(seed),
    ).fit_predict(Z)
    km_p = KMeans(n_clusters=k_target, n_init=15, random_state=int(seed)).fit_predict(Z)
    for hname, pred in (("gmm_oracle_k", gmm_p), ("kmeans_oracle_k", km_p)):
        mh = score_partition(y, pred)
        rows.append(
            dict(
                sample=sample,
                cohort=cohort,
                donor=donor,
                seed=seed,
                method=method,
                graph="none",
                protocol=hname,
                embed_s=embed_s,
                res=np.nan,
                sil=np.nan,
                post="none",
                raw_k=k_target,
                **mh,
            )
        )
    return rows


def _is_valid_cache(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        df = pd.read_table(path)
        return len(df) == EXPECTED_ROWS_PER_SLICE
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method", required=True, choices=["STAGATE", "GraphST", "SEDR"]
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    import torch

    device = torch.device(f"cuda:{args.gpu}")
    data_root = Path(
        os.environ.get(
            "REALM_DATA_ROOT", str(Path(__file__).resolve().parents[3] / "data")
        )
    )
    proc_root = (
        data_root / "processed" if (data_root / "processed").is_dir() else data_root
    )
    out_dir = Path(
        os.environ.get(
            "REALM_OUT_DIR",
            str(Path(__file__).resolve().parents[3] / "results/graph_readout"),
        )
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    part_dir = out_dir / f"parts_{args.method}"
    part_dir.mkdir(exist_ok=True)

    runners = {"STAGATE": _run_stagate, "GraphST": _run_graphst, "SEDR": _run_sedr}
    runner = runners[args.method]
    slices = get_all_26_slices(proc_root)

    t_all = time.perf_counter()
    pending = []

    def _flush(force_all=False):
        keep = []
        for item in pending:
            sample, cohort, n_obs, fout, t0, futs = item
            if force_all or all(f.done() for f in futs):
                rows = []
                for f in futs:
                    rows.extend(f.result())
                df_s = pd.DataFrame(rows)
                tmp = fout.with_suffix(".tsv.tmp")
                df_s.to_csv(tmp, sep="\t", index=False, float_format="%.10g")
                tmp.replace(fout)
                print(
                    f"DONE {args.method} {sample} ({cohort}, n={n_obs}) wall={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
            else:
                keep.append(item)
        pending[:] = keep

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=ctx) as ex:
        for sample, cohort, donor, h5p in slices:
            fout = part_dir / f"{sample}.tsv"
            if _is_valid_cache(fout):
                print(f"CACHED {args.method} {sample}", flush=True)
                continue
            t0 = time.perf_counter()
            adata = ad.read_h5ad(h5p)
            y = np.unique(adata.obs["domain"].astype(str).values, return_inverse=True)[
                1
            ]
            k_target = int(len(np.unique(y)))
            futs = []
            for seed in SEEDS:
                Z, embed_s = runner(adata, seed=seed, device=device)
                futs.append(
                    ex.submit(
                        _eval_one_seed,
                        sample,
                        cohort,
                        donor,
                        seed,
                        args.method,
                        Z,
                        y,
                        k_target,
                        embed_s,
                    )
                )
            pending.append((sample, cohort, int(adata.n_obs), fout, t0, futs))
            _flush(force_all=False)
            while len(pending) >= 3:
                sample_old, cohort_old, n_obs_old, fout_old, t0_old, futs_old = (
                    pending.pop(0)
                )
                rows = []
                for f in futs_old:
                    rows.extend(f.result())
                df_s = pd.DataFrame(rows)
                tmp = fout_old.with_suffix(".tsv.tmp")
                df_s.to_csv(tmp, sep="\t", index=False, float_format="%.10g")
                tmp.replace(fout_old)
                print(
                    f"DONE {args.method} {sample_old} ({cohort_old}, n={n_obs_old}) wall={time.perf_counter() - t0_old:.1f}s",
                    flush=True,
                )
        _flush(force_all=True)

    dfs = [pd.read_table(part_dir / f"{sample}.tsv") for sample, _, _, _ in slices]
    full = pd.concat(dfs, ignore_index=True)
    full.to_csv(
        out_dir / f"{args.method}_graphs.tsv",
        sep="\t",
        index=False,
        float_format="%.10g",
    )
    print(
        f"ALL_DONE {args.method} rows={len(full)} in {time.perf_counter() - t_all:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
