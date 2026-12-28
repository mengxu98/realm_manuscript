from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import os
import subprocess
import time
import warnings
import anndata as ad
import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from umap.umap_ import fuzzy_simplicial_set

from benchmark import (
    inputs,
    load,
    save,
    seeds,
    Run_GPCA,
    cellcharter,
    delaunay,
    StandardScaler,
    PCA,
    root as final_root,
)
from score import graph_edges, components, metrics
from solver import run_realm_diagnostic

warnings.filterwarnings("ignore")

AUTO_GRID = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2)
SCAN_GRID = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0)

DATA_ROOT = Path(
    os.environ.get("REALM_DATA_ROOT", str(Path(__file__).resolve().parents[3] / "data"))
)
CROSS_SPECS = [
    (
        "starmap_visual_cortex",
        "STARmap",
        "STARmap",
        str(
            DATA_ROOT
            / "processed/tier3_ext_crossplatform/starmap_mouse_visual_cortex_by3.h5ad"
        ),
    ),
    (
        "mouse_brain_ant1",
        "MouseBrain",
        "MouseBrain",
        str(DATA_ROOT / "processed/tier3_ext_new_cohorts/mouse_brain_ant1.h5ad"),
    ),
    (
        "melanoma_thrane",
        "Melanoma",
        "Melanoma",
        str(DATA_ROOT / "processed/tier3_ext_new_cohorts/melanoma_thrane.h5ad"),
    ),
    (
        "xenium_rep1_roi",
        "XeniumROI",
        "Xenium_Rep1",
        str(DATA_ROOT / "processed/tier3_ext_xenium_breast/xenium_rep1_tumor_roi.h5ad"),
    ),
    (
        "xenium_rep2_roi",
        "XeniumROI",
        "Xenium_Rep2",
        str(DATA_ROOT / "processed/tier3_ext_xenium_breast/xenium_rep2_tumor_roi.h5ad"),
    ),
]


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


def eval_gmm_km(Z, y, k_target, seed, edges, comp):
    Z_arr = np.asarray(Z, dtype=np.float64)
    out = {}
    gmm_pred = GaussianMixture(
        n_components=k_target,
        covariance_type="diag",
        n_init=5,
        reg_covar=1e-5,
        random_state=int(seed),
    ).fit_predict(Z_arr)
    km_pred = KMeans(
        n_clusters=k_target, n_init=15, random_state=int(seed)
    ).fit_predict(Z_arr)
    for name, pred in (("gmm_oracle_k", gmm_pred), ("kmeans_oracle_k", km_pred)):
        m = metrics(y, pred, edges, comp)
        m["nmi"] = float(normalized_mutual_info_score(y, pred))
        out[name] = m
    return out


def geometry_metrics(Z, y, xy):
    Z = np.asarray(Z, dtype=np.float64)
    n = Z.shape[0]
    k = min(15, n - 1)
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(Z)
    _, idx = nn.kneighbors(Z)
    nbr_y = y[idx[:, 1:]]
    knn_purity = float(np.mean(nbr_y == y[:, None]))

    ks = min(6, n - 1)
    nns = NearestNeighbors(n_neighbors=ks + 1, metric="euclidean").fit(xy)
    _, idxs = nns.kneighbors(xy)
    s_i = np.repeat(np.arange(n), ks)
    s_j = idxs[:, 1:].reshape(-1)
    z_dist = np.linalg.norm(Z[s_i] - Z[s_j], axis=1)
    same = y[s_i] == y[s_j]
    d_within = float(np.mean(z_dist[same])) if np.any(same) else np.nan
    d_cross = float(np.mean(z_dist[~same])) if np.any(~same) else np.nan
    boundary_ratio = (
        float(d_cross / max(d_within, 1e-12))
        if (np.isfinite(d_cross) and np.isfinite(d_within))
        else np.nan
    )

    uniq = np.unique(y)
    cents = np.vstack([Z[y == c].mean(axis=0) for c in uniq])
    within_sq = np.mean(
        [
            np.mean(np.sum((Z[y == c] - cents[i]) ** 2, axis=1))
            for i, c in enumerate(uniq)
        ]
    )
    if len(uniq) > 1:
        pdist_sq = []
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                pdist_sq.append(float(np.sum((cents[i] - cents[j]) ** 2)))
        bw_ratio = float(np.sqrt(np.mean(pdist_sq) / max(within_sq, 1e-12)))
    else:
        bw_ratio = np.nan
    return dict(
        knn15_purity=knn_purity,
        d_within_sp=d_within,
        d_cross_sp=d_cross,
        boundary_ratio=boundary_ratio,
        bw_ratio=bw_ratio,
    )


def get_banksy_embeddings(sample, x, xy, is_core):
    if is_core:
        ref_dir = final_root / "refs" / sample
        if (ref_dir / "bank0.8_53.bin").exists():
            return ref_dir
    out_dir = Path("banksy_cache") / sample
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / "done").exists():
        np.savetxt(out_dir / "coords.tsv", xy)
        np.asarray(x, dtype=np.float64, order="C").tofile(out_dir / "expr.bin")
        subprocess.run(
            [
                "Rscript",
                "--vanilla",
                str(final_root / "banksy.R"),
                str(out_dir),
                str(x.shape[1]),
                ",".join(map(str, seeds)),
            ],
            check=True,
        )
        (out_dir / "done").write_text("ok\n")
    return out_dir


def cohort_of(sample, donor):
    if sample.startswith("maynard_dlpfc"):
        return "DLPFC_cal" if donor == "Br5292" else "DLPFC_noncal"
    if sample.startswith("her2st"):
        return "HER2st"
    if sample.startswith("hbrc1"):
        return "HBRC1"
    return donor


def process_sample(task):
    kind, item = task
    out_dir = Path("parts_graphs")
    out_dir.mkdir(exist_ok=True)
    if kind == "core":
        p, donor, h = item
        sample = p.stem
        cohort = cohort_of(sample, donor)
        platform = "ST" if sample.startswith("her2st") else "Visium"
        is_core = True
    else:
        sample, cohort, donor, path_str = item
        platform = "ST" if sample == "melanoma_thrane" else "Visium"
        is_core = False

    f_a = out_dir / f"{sample}_partA.tsv"
    f_b = out_dir / f"{sample}_partB.tsv"
    f_bs = out_dir / f"{sample}_partB_scan.tsv"
    f_c = out_dir / f"{sample}_partC.tsv"
    if f_a.exists() and f_b.exists() and f_bs.exists() and f_c.exists():
        return (
            pd.read_table(f_a),
            pd.read_table(f_b),
            pd.read_table(f_bs),
            pd.read_table(f_c),
        )

    t0 = time.perf_counter()
    if is_core:
        x, xy, y, _ = load(item)
    else:
        a = ad.read_h5ad(path_str)
        hv = a.var["highly_variable"].values.astype(bool)
        Xm = a.X[:, hv]
        x = np.asarray(
            Xm.toarray() if sparse.issparse(Xm) else Xm, dtype=np.float64, order="C"
        )
        xy = np.asarray(a.obsm["spatial"], dtype=np.float64)
        y = np.unique(a.obs["domain"].astype(str).values, return_inverse=True)[1]

    k_target = int(len(np.unique(y)))
    edges = graph_edges(xy)
    comp = components(y, edges)

    banksy_dir = get_banksy_embeddings(sample, x, xy, is_core)
    gp, _ = Run_GPCA(
        ad.AnnData(x - x.mean(0)),
        location=xy,
        platform=platform,
        n_components=20,
        mode="exact",
        _lambda=0.5,
    )
    gp = np.asarray(gp, dtype=np.float64)
    agg = cellcharter()
    adj = delaunay(xy)

    rows_a, rows_b, rows_bs, rows_c = [], [], [], []
    do_part_c = cohort in ("DLPFC_cal", "DLPFC_noncal", "HER2st")

    for seed in seeds:
        pcs = PCA(n_components=20, random_state=int(seed)).fit_transform(x)
        cc = StandardScaler().fit_transform(agg(adj, pcs, [0, 1, 2, 3], ["mean"]))
        b02 = np.fromfile(banksy_dir / f"bank0.2_{seed}.bin").reshape(len(x), 20)
        b08 = np.fromfile(banksy_dir / f"bank0.8_{seed}.bin").reshape(len(x), 20)

        realm_res = run_realm_diagnostic(
            x,
            xy,
            seed=seed,
            n_jobs=2,
            max_iters=8,
            update_edges=True,
            update_basis=True,
            use_macro=True,
            subspace_rank=3,
            adaptive_rank=True,
            return_graphs=True,
            return_z_history=do_part_c,
        )
        assert realm_res["cg_converged"] and realm_res["energy_monotone"]

        embs = {
            "REALM": realm_res["Z"],
            "Initial": realm_res["Z_init"],
            "PCA": pcs,
            "GraphPCA": gp,
            "BANKSY_0.2": b02,
            "BANKSY_0.8": b08,
            "CellCharter_agg": cc,
        }

        for mname, Z in embs.items():
            graphs = build_graphs_from_embedding(Z, seed=seed, k=15)
            for gname, g in graphs.items():
                p_auto, res_auto, sil_auto = leiden_auto_unified(g, Z, seed)
                ma = metrics(y, p_auto, edges, comp)
                rows_a.append(
                    dict(
                        sample=sample,
                        cohort=cohort,
                        donor=donor,
                        seed=seed,
                        method=mname,
                        graph=gname,
                        protocol="auto_leiden",
                        macro=ma["macro"],
                        ari=ma["ari"],
                        nmi=float(normalized_mutual_info_score(y, p_auto)),
                        n_clusters=int(len(np.unique(p_auto))),
                        raw_k=int(len(np.unique(p_auto))),
                        res=res_auto,
                        sil=sil_auto,
                        post="none",
                        split=ma["split"],
                        merge=ma["merge"],
                        false_cut=ma["false_cut"],
                        missed_cut=ma["missed_cut"],
                        cut_f1=ma["cut_f1"],
                        island_iou=ma["island_iou"],
                    )
                )

                p_ex, post_ex, res_ex, raw_k = leiden_exact_unified(
                    g, Z, k_target, seed
                )
                me = metrics(y, p_ex, edges, comp)
                rows_a.append(
                    dict(
                        sample=sample,
                        cohort=cohort,
                        donor=donor,
                        seed=seed,
                        method=mname,
                        graph=gname,
                        protocol="exact_leiden",
                        macro=me["macro"],
                        ari=me["ari"],
                        nmi=float(normalized_mutual_info_score(y, p_ex)),
                        n_clusters=int(len(np.unique(p_ex))),
                        raw_k=raw_k,
                        res=res_ex,
                        sil=np.nan,
                        post=post_ex,
                        split=me["split"],
                        merge=me["merge"],
                        false_cut=me["false_cut"],
                        missed_cut=me["missed_cut"],
                        cut_f1=me["cut_f1"],
                        island_iou=me["island_iou"],
                    )
                )

            gk = eval_gmm_km(Z, y, k_target, seed, edges, comp)
            for hname, mh in gk.items():
                rows_a.append(
                    dict(
                        sample=sample,
                        cohort=cohort,
                        donor=donor,
                        seed=seed,
                        method=mname,
                        graph="none",
                        protocol=hname,
                        macro=mh["macro"],
                        ari=mh["ari"],
                        nmi=mh["nmi"],
                        n_clusters=k_target,
                        raw_k=k_target,
                        res=np.nan,
                        sil=np.nan,
                        post="none",
                        split=mh["split"],
                        merge=mh["merge"],
                        false_cut=mh["false_cut"],
                        missed_cut=mh["missed_cut"],
                        cut_f1=mh["cut_f1"],
                        island_iou=mh["island_iou"],
                    )
                )

        g_A0 = csr_to_igraph(realm_res["A_init"])
        g_AT = csr_to_igraph(realm_res["A_final"])
        g_Ae0 = csr_to_igraph(realm_res["Ae_init"])
        g_AeT = csr_to_igraph(realm_res["Ae_final"])
        Z0 = realm_res["Z_init"]
        ZT = realm_res["Z"]

        combos = [
            ("A0_on_Z0", g_A0, Z0),
            ("A0_on_ZT", g_A0, ZT),
            ("AT_on_Z0", g_AT, Z0),
            ("AT_on_ZT", g_AT, ZT),
            ("Ae0_on_Z0", g_Ae0, Z0),
            ("AeT_on_ZT", g_AeT, ZT),
        ]
        for cname, g_nat, Z_ref in combos:
            p_auto, res_auto, sil_auto = leiden_auto_unified(g_nat, Z_ref, seed)
            ma = metrics(y, p_auto, edges, comp)
            rows_b.append(
                dict(
                    sample=sample,
                    cohort=cohort,
                    donor=donor,
                    seed=seed,
                    combo=cname,
                    protocol="auto_leiden",
                    macro=ma["macro"],
                    ari=ma["ari"],
                    nmi=float(normalized_mutual_info_score(y, p_auto)),
                    n_clusters=int(len(np.unique(p_auto))),
                    raw_k=int(len(np.unique(p_auto))),
                    res=res_auto,
                    sil=sil_auto,
                    post="none",
                    split=ma["split"],
                    false_cut=ma["false_cut"],
                    cut_f1=ma["cut_f1"],
                    island_iou=ma["island_iou"],
                )
            )
            p_ex, post_ex, res_ex, raw_k = leiden_exact_unified(
                g_nat, Z_ref, k_target, seed
            )
            me = metrics(y, p_ex, edges, comp)
            rows_b.append(
                dict(
                    sample=sample,
                    cohort=cohort,
                    donor=donor,
                    seed=seed,
                    combo=cname,
                    protocol="exact_leiden",
                    macro=me["macro"],
                    ari=me["ari"],
                    nmi=float(normalized_mutual_info_score(y, p_ex)),
                    n_clusters=int(len(np.unique(p_ex))),
                    raw_k=raw_k,
                    res=res_ex,
                    sil=np.nan,
                    post=post_ex,
                    split=me["split"],
                    false_cut=me["false_cut"],
                    cut_f1=me["cut_f1"],
                    island_iou=me["island_iou"],
                )
            )

        for gname_scan, g_nat in (
            ("A0", g_A0),
            ("AT", g_AT),
            ("Ae0", g_Ae0),
            ("AeT", g_AeT),
        ):
            for res in SCAN_GRID:
                part = leidenalg.find_partition(
                    g_nat,
                    leidenalg.RBConfigurationVertexPartition,
                    weights="weight",
                    resolution_parameter=float(res),
                    seed=int(seed),
                )
                pred = np.asarray(part.membership, dtype=np.int64)
                ms = metrics(y, pred, edges, comp)
                rows_bs.append(
                    dict(
                        sample=sample,
                        cohort=cohort,
                        donor=donor,
                        seed=seed,
                        graph=gname_scan,
                        res=float(res),
                        k=int(len(np.unique(pred))),
                        macro=ms["macro"],
                        ari=ms["ari"],
                        cut_f1=ms["cut_f1"],
                        false_cut=ms["false_cut"],
                    )
                )

        if do_part_c and realm_res["Z_history"] is not None:
            for it_idx, Zt in enumerate(realm_res["Z_history"]):
                gm = geometry_metrics(Zt, y, xy)
                gk = eval_gmm_km(Zt, y, k_target, seed, edges, comp)
                gs = build_graphs_from_embedding(Zt, seed=seed, k=15)
                p_g1_ex, _, _, _ = leiden_exact_unified(
                    gs["G1_global_avg"], Zt, k_target, seed
                )
                p_g5_ex, _, _, _ = leiden_exact_unified(
                    gs["G5_umap_fuzzy"], Zt, k_target, seed
                )
                p_g1_au, _, _ = leiden_auto_unified(gs["G1_global_avg"], Zt, seed)
                p_g5_au, _, _ = leiden_auto_unified(gs["G5_umap_fuzzy"], Zt, seed)
                m_g1_ex = metrics(y, p_g1_ex, edges, comp)
                m_g5_ex = metrics(y, p_g5_ex, edges, comp)
                m_g1_au = metrics(y, p_g1_au, edges, comp)
                m_g5_au = metrics(y, p_g5_au, edges, comp)
                rows_c.append(
                    dict(
                        sample=sample,
                        cohort=cohort,
                        donor=donor,
                        seed=seed,
                        iteration=it_idx,
                        **gm,
                        gmm_f1=gk["gmm_oracle_k"]["macro"],
                        gmm_ari=gk["gmm_oracle_k"]["ari"],
                        km_f1=gk["kmeans_oracle_k"]["macro"],
                        km_ari=gk["kmeans_oracle_k"]["ari"],
                        g1_ex_f1=m_g1_ex["macro"],
                        g1_ex_ari=m_g1_ex["ari"],
                        g5_ex_f1=m_g5_ex["macro"],
                        g5_ex_ari=m_g5_ex["ari"],
                        g1_au_f1=m_g1_au["macro"],
                        g1_au_ari=m_g1_au["ari"],
                        g5_au_f1=m_g5_au["macro"],
                        g5_au_ari=m_g5_au["ari"],
                    )
                )

    df_a = pd.DataFrame(rows_a)
    df_b = pd.DataFrame(rows_b)
    df_bs = pd.DataFrame(rows_bs)
    df_c = pd.DataFrame(rows_c)
    save(df_a, f_a)
    save(df_b, f_b)
    save(df_bs, f_bs)
    save(df_c, f_c)
    print(f"DONE {sample} ({cohort}) in {time.perf_counter() - t0:.1f}s", flush=True)
    return df_a, df_b, df_bs, df_c


def main():
    t0 = time.perf_counter()
    tasks = [("core", j) for j in inputs()] + [("cross", s) for s in CROSS_SPECS]
    print(
        f"Starting Graph Readout diagnostic across {len(tasks)} samples x {len(seeds)} seeds...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=12, mp_context=get_context("spawn")) as pool:
        res = list(pool.map(process_sample, tasks))
    save(pd.concat([r[0] for r in res], ignore_index=True), Path("partA_graphs.tsv"))
    save(pd.concat([r[1] for r in res], ignore_index=True), Path("partB_native.tsv"))
    save(pd.concat([r[2] for r in res], ignore_index=True), Path("partB_scan.tsv"))
    c_dfs = [r[3] for r in res if len(r[3]) > 0]
    save(pd.concat(c_dfs, ignore_index=True), Path("partC_rounds.tsv"))
    print(f"ALL_GRAPH_READOUT_DONE in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
