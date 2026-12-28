from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors

from benchmark import (
    inputs,
    load,
    save,
    seeds,
    evaluate,
    Run_GPCA,
    ad,
    PCA,
    root as final_root,
)
from score import grid, legacy, partitions, graph_edges, components, metrics
from eval.clustering_heads import _build_igraph_from_embedding
from solver import run_realm_diagnostic


def edge_quality(A, y):
    if A is None:
        return dict(eff=np.nan, cross=np.nan, auroc=np.nan, auprc=np.nan)
    i, j = A.nonzero()
    w = A.data
    d = A.sum(axis=1).A1
    eff = float(np.mean((d * d) / np.maximum(A.multiply(A).sum(axis=1).A1, 1e-30)))
    cross = float(w[y[i] != y[j]].sum() / max(float(w.sum()), 1e-30))
    mask = i < j
    same = (y[i[mask]] == y[j[mask]]).astype(np.int32)
    wm = w[mask]
    if len(np.unique(same)) < 2:
        auroc = np.nan
        auprc = np.nan
    else:
        auroc = float(roc_auc_score(same, wm))
        auprc = float(average_precision_score(same, wm))
    return dict(eff=eff, cross=cross, auroc=auroc, auprc=auprc)


def build_locbw_sym_igraph(Z, k=15):
    n = Z.shape[0]
    k_eff = min(int(k), max(2, n - 1))
    nn = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean").fit(Z)
    dists, indices = nn.kneighbors(Z)
    d_nbr = dists[:, 1:]
    idx_nbr = indices[:, 1:]
    pos = d_nbr[d_nbr > 0]
    g_med = max(float(np.median(pos)) if len(pos) > 0 else 1.0, 1e-8)
    k_loc = max(0, min(k_eff - 1, k_eff // 2))
    sigma_i = np.where(d_nbr[:, k_loc] > 1e-8, d_nbr[:, k_loc], g_med)
    rows = np.repeat(np.arange(n, dtype=np.int64), k_eff)
    cols = idx_nbr.reshape(-1).astype(np.int64)
    d_flat = d_nbr.reshape(-1)
    denom = np.maximum(sigma_i[rows] * sigma_i[cols], 1e-16)
    vals = np.maximum(np.exp(-((d_flat * d_flat) / denom)), 1e-8)
    mask = rows != cols
    A = sparse.csr_matrix((vals[mask], (rows[mask], cols[mask])), shape=(n, n))
    A = (0.5 * (A + A.T)).tocsr()
    A.eliminate_zeros()
    rs = np.asarray(A.sum(axis=1)).ravel()
    inv = np.divide(1.0, rs, out=np.zeros_like(rs), where=rs > 1e-12)
    A = (sparse.diags(inv) @ A).tocsr()
    A = (0.5 * (A + A.T)).tocsr()
    A.data = np.maximum(A.data, 1e-8)
    return csr_to_igraph(A)


def csr_to_igraph(A):
    u = sparse.triu(A, k=1).tocoo()
    g = ig.Graph(
        n=A.shape[0], edges=list(zip(u.row.tolist(), u.col.tolist())), directed=False
    )
    g.es["weight"] = u.data.astype(float).tolist()
    return g


def leiden_exact_k_graph(g, Z, k_target, seed):
    lo, hi = 1e-5, 10.0
    best_pred = None
    best_err = 10**9
    best_res = 1.0
    for _ in range(24):
        mid = float(np.sqrt(lo * hi))
        part = leidenalg.find_partition(
            g,
            leidenalg.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=mid,
            seed=int(seed),
        )
        pred = np.asarray(part.membership, dtype=np.int64)
        k_cur = int(len(np.unique(pred)))
        err = abs(k_cur - k_target)
        if err < best_err:
            best_err = err
            best_pred = pred
            best_res = mid
        if k_cur == k_target:
            return pred, "none", mid, k_cur
        if k_cur < k_target:
            lo = mid
        else:
            hi = mid
    raw_k = int(len(np.unique(best_pred)))
    if raw_k > k_target:
        uniq = np.unique(best_pred)
        cents = np.vstack([Z[best_pred == c].mean(axis=0) for c in uniq])
        merge = AgglomerativeClustering(
            n_clusters=k_target, linkage="ward"
        ).fit_predict(cents)
        lut = {int(u): int(m) for u, m in zip(uniq, merge)}
        out = np.array([lut[int(c)] for c in best_pred], dtype=np.int64)
        return out, "ward_merge", best_res, raw_k
    out = best_pred.copy()
    while len(np.unique(out)) < k_target:
        uniq, cnts = np.unique(out, return_counts=True)
        big = int(uniq[np.argmax(cnts)])
        idx = np.where(out == big)[0]
        if len(idx) < 2:
            break
        sub = KMeans(n_clusters=2, n_init=10, random_state=int(seed)).fit_predict(
            Z[idx]
        )
        if np.all(sub == sub[0]):
            half = len(idx) // 2
            if half < 1:
                break
            out[idx[half:]] = int(out.max()) + 1
        else:
            out[idx[sub == 1]] = int(out.max()) + 1
    return out, "two_means_split", best_res, raw_k


def leiden_auto_graph(g, Z, seed):
    n = Z.shape[0]
    sub = (
        np.random.default_rng(seed).choice(n, 2000, replace=False)
        if n > 2000
        else np.arange(n)
    )
    best_sil = -2.0
    best_pred = np.zeros(n, dtype=np.int64)
    best_res = legacy[0]
    for r in legacy:
        part = leidenalg.find_partition(
            g,
            leidenalg.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=float(r),
            seed=int(seed),
        )
        pred = np.asarray(part.membership, dtype=np.int64)
        k = len(np.unique(pred[sub]))
        sil = (
            float(silhouette_score(Z[sub], pred[sub], metric="cosine"))
            if 1 < k < len(sub)
            else -1.5
        )
        if sil > best_sil:
            best_sil = sil
            best_pred = pred
            best_res = float(r)
    return best_pred, best_res, best_sil


def job_mechanistic_and_frozen(job):
    p, donor, _ = job
    out_dir = Path("parts_mech")
    out_dir.mkdir(exist_ok=True)
    f_scan = out_dir / f"{p.stem}_scan.tsv"
    f_heads = out_dir / f"{p.stem}_heads.tsv"
    f_edges = out_dir / f"{p.stem}_edges.tsv"
    f_long = out_dir / f"{p.stem}_long.tsv"
    f_stab = out_dir / f"{p.stem}_stab.tsv"
    if (
        f_scan.exists()
        and f_heads.exists()
        and f_edges.exists()
        and f_long.exists()
        and f_stab.exists()
    ):
        return (
            pd.read_table(f_scan),
            pd.read_table(f_heads),
            pd.read_table(f_edges),
            pd.read_table(f_long),
            pd.read_table(f_stab),
        )

    x, xy, y, _ = load(job)
    edges = graph_edges(xy)
    comp = components(y, edges)
    is_br5292 = donor == "Br5292"
    is_dev = donor in ("HBRC1", "Br5292")

    scan_rows, head_rows, edge_rows, long_rows = [], [], [], []
    auto_preds = {}

    for seed in seeds:
        if is_br5292:
            full_res = run_realm_diagnostic(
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
                return_edge_history=True,
            )
            assert full_res["energy_monotone"] and full_res["cg_converged"]
            assert full_res["n_components_init"] == full_res["n_components_final"]
            eq_full_e = edge_quality(full_res["Ae_final"], y)
            eq_full_s = edge_quality(full_res["As_final"], y)

            variants = [
                (
                    "frozen_P0",
                    dict(
                        max_iters=8,
                        update_edges=True,
                        update_basis=True,
                        use_macro=True,
                        freeze_memberships=True,
                        subspace_rank=3,
                        adaptive_rank=True,
                        return_edge_history=True,
                    ),
                ),
                (
                    "initial",
                    dict(
                        max_iters=1,
                        update_edges=False,
                        update_basis=False,
                        use_macro=False,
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
                        max_iters=8,
                        update_edges=True,
                        update_basis=True,
                        use_macro=False,
                        return_edge_history=True,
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
                        return_edge_history=True,
                    ),
                ),
                (
                    "centroid_edge_only",
                    dict(
                        max_iters=8,
                        update_edges=True,
                        update_basis=True,
                        use_macro=True,
                        proj_in_z=False,
                        subspace_rank=0,
                        adaptive_rank=False,
                        return_edge_history=True,
                    ),
                ),
                (
                    "fixed_r1",
                    dict(
                        max_iters=8,
                        update_edges=True,
                        update_basis=True,
                        use_macro=True,
                        subspace_rank=1,
                        adaptive_rank=False,
                        return_edge_history=True,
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
                        return_edge_history=True,
                    ),
                ),
                (
                    "uncoupled_r3",
                    dict(
                        max_iters=8,
                        update_edges=True,
                        update_basis=True,
                        use_macro=True,
                        beta=0.0,
                        subspace_rank=3,
                        adaptive_rank=True,
                        return_edge_history=True,
                    ),
                ),
                (
                    "sharp_neff_1step",
                    dict(
                        max_iters=1,
                        update_edges=False,
                        update_basis=False,
                        use_macro=False,
                        sharpen_target=(eq_full_e["eff"], eq_full_s["eff"]),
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
            ]
            results_map = {"full_adaptive": full_res}
        else:
            variants = [
                (
                    "frozen_P0",
                    dict(
                        max_iters=8,
                        update_edges=True,
                        update_basis=True,
                        use_macro=True,
                        freeze_memberships=True,
                        subspace_rank=3,
                        adaptive_rank=True,
                        return_edge_history=True,
                    ),
                ),
            ]
            results_map = {}

        for name, kw in variants:
            res = run_realm_diagnostic(x, xy, seed=seed, n_jobs=2, **kw)
            assert res["cg_converged"], (p.stem, seed, name)
            if name != "centroid_edge_only":
                assert res["energy_monotone"], (p.stem, seed, name)
            assert res["n_components_init"] == res["n_components_final"]
            results_map[name] = res

        for name, res in results_map.items():
            eq_e = edge_quality(res["Ae_final"], y)
            eq_s = edge_quality(res["As_final"], y)
            tr_end = res["trajectory"][-1]
            if res["A_e_history"] is not None:
                for it_idx, (ae_t, as_t) in enumerate(
                    zip(res["A_e_history"], res["A_s_history"])
                ):
                    qe = edge_quality(ae_t, y)
                    qs = edge_quality(as_t, y)
                    tr_t = res["trajectory"][it_idx]
                    edge_rows.append(
                        dict(
                            sample=p.stem,
                            donor=donor,
                            is_dev=is_dev,
                            seed=seed,
                            method=name,
                            iteration=it_idx,
                            eff_e=qe["eff"],
                            cross_e=qe["cross"],
                            auroc_e=qe["auroc"],
                            auprc_e=qe["auprc"],
                            eff_s=qs["eff"],
                            cross_s=qs["cross"],
                            auroc_s=qs["auroc"],
                            auprc_s=qs["auprc"],
                            energy=tr_t["energy"],
                            subspace_delta=tr_t["subspace_delta"],
                            mean_rank=tr_t["mean_rank"],
                            p_entropy=tr_t["p_entropy"],
                            proj_rel_shift=tr_t["proj_rel_shift"],
                        )
                    )
            else:
                edge_rows.append(
                    dict(
                        sample=p.stem,
                        donor=donor,
                        is_dev=is_dev,
                        seed=seed,
                        method=name,
                        iteration=int(res["n_iters_run"]),
                        eff_e=eq_e["eff"],
                        cross_e=eq_e["cross"],
                        auroc_e=eq_e["auroc"],
                        auprc_e=eq_e["auprc"],
                        eff_s=eq_s["eff"],
                        cross_s=eq_s["cross"],
                        auroc_s=eq_s["auroc"],
                        auprc_s=eq_s["auprc"],
                        energy=tr_end["energy"],
                        subspace_delta=tr_end["subspace_delta"],
                        mean_rank=tr_end["mean_rank"],
                        p_entropy=tr_end["p_entropy"],
                        proj_rel_shift=tr_end["proj_rel_shift"],
                    )
                )

            best_sil = -1e9
            best_pred = None
            for r, pred, sil in partitions(res["Z"], seed, grid):
                m = metrics(y, pred, edges, comp)
                scan_rows.append(
                    dict(
                        sample=p.stem,
                        donor=donor,
                        is_dev=is_dev,
                        seed=seed,
                        method=name,
                        resolution=r,
                        sil=sil,
                        n_iters=res["n_iters_run"],
                        eff_e=eq_e["eff"],
                        cross_e=eq_e["cross"],
                        auroc_e=eq_e["auroc"],
                        auprc_e=eq_e["auprc"],
                        eff_s=eq_s["eff"],
                        cross_s=eq_s["cross"],
                        auroc_s=eq_s["auroc"],
                        auprc_s=eq_s["auprc"],
                        **m,
                    )
                )
                if r in legacy and sil > best_sil:
                    best_sil = sil
                    best_pred = pred
            auto_preds[(name, seed)] = best_pred

            for head in ("leiden_exact_k", "kmeans_oracle_k", "gmm_oracle_k"):
                _, mh = evaluate(res["Z"], y, seed, head, edges, comp)
                head_rows.append(
                    dict(
                        sample=p.stem,
                        donor=donor,
                        is_dev=is_dev,
                        seed=seed,
                        method=name,
                        head=head,
                        n_iters=res["n_iters_run"],
                        sharp_alpha_e=res["sharp_alpha_e"],
                        sharp_alpha_s=res["sharp_alpha_s"],
                        **mh,
                    )
                )

        if is_br5292:
            long_res = run_realm_diagnostic(
                x,
                xy,
                seed=seed,
                n_jobs=2,
                max_iters=31,
                energy_tol=0.0,
                subspace_tol=0.0,
                update_edges=True,
                update_basis=True,
                use_macro=True,
                subspace_rank=3,
                adaptive_rank=True,
                return_edge_history=True,
                return_z_history=True,
            )
            assert long_res["energy_monotone"] and long_res["cg_converged"]
            for ckpt in (0, 1, 2, 3, 5, 7, 15, 30):
                if ckpt >= len(long_res["Z_history"]):
                    continue
                zt = long_res["Z_history"][ckpt]
                qe = edge_quality(long_res["A_e_history"][ckpt], y)
                qs = edge_quality(long_res["A_s_history"][ckpt], y)
                tr_t = long_res["trajectory"][ckpt]
                best_row = None
                best_s = -1e9
                for r, pred, sil in partitions(zt, seed, legacy):
                    if sil > best_s:
                        best_s = sil
                        best_row = (r, metrics(y, pred, edges, comp))
                r_b, m_b = best_row
                long_rows.append(
                    dict(
                        sample=p.stem,
                        donor=donor,
                        seed=seed,
                        iteration=ckpt,
                        energy=tr_t["energy"],
                        rel_energy_drop=tr_t["rel_energy_drop"],
                        subspace_delta=tr_t["subspace_delta"],
                        eff_e=qe["eff"],
                        cross_e=qe["cross"],
                        auroc_e=qe["auroc"],
                        eff_s=qs["eff"],
                        cross_s=qs["cross"],
                        auroc_s=qs["auroc"],
                        resolution=r_b,
                        **m_b,
                    )
                )

    stab_rows = []
    for name in sorted({k[0] for k in auto_preds}):
        aris = []
        for idx_a in range(len(seeds)):
            for idx_b in range(idx_a + 1, len(seeds)):
                aris.append(
                    adjusted_rand_score(
                        auto_preds[(name, seeds[idx_a])],
                        auto_preds[(name, seeds[idx_b])],
                    )
                )
        stab_rows.append(
            dict(
                sample=p.stem,
                donor=donor,
                is_dev=is_dev,
                method=name,
                cross_seed_ari=float(np.mean(aris)),
            )
        )

    df_scan = pd.DataFrame(scan_rows)
    df_heads = pd.DataFrame(head_rows)
    df_edges = pd.DataFrame(edge_rows)
    df_long = pd.DataFrame(long_rows)
    df_stab = pd.DataFrame(stab_rows)
    save(df_scan, f_scan)
    save(df_heads, f_heads)
    save(df_edges, f_edges)
    save(df_long, f_long)
    save(df_stab, f_stab)
    print(f"DONE_MECH_FROZEN {p.stem}", flush=True)
    return df_scan, df_heads, df_edges, df_long, df_stab


def job_br5292_readout_structure(job):
    p, donor, _ = job
    out_dir = Path("parts_br5292_rs")
    out_dir.mkdir(exist_ok=True)
    f_ro = out_dir / f"{p.stem}_readout.tsv"
    f_st = out_dir / f"{p.stem}_structure.tsv"
    if f_ro.exists() and f_st.exists():
        return pd.read_table(f_ro), pd.read_table(f_st)

    x, xy, y, _ = load(job)
    edges = graph_edges(xy)
    comp = components(y, edges)
    k_true = int(len(np.unique(y)))

    gp, _ = Run_GPCA(
        ad.AnnData(x - x.mean(0)),
        location=xy,
        platform="Visium",
        n_components=20,
        mode="exact",
        _lambda=0.5,
    )
    ro_rows, st_rows = [], []

    for seed in seeds:
        res = run_realm_diagnostic(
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
        )
        assert res["energy_monotone"] and res["cg_converged"]
        Z0 = res["Z_init"]
        ZT = res["Z"]

        graphs = {
            "Z_euclid_paper": _build_igraph_from_embedding(ZT),
            "Z_locbw_sym": build_locbw_sym_igraph(ZT, k=15),
            "A0": csr_to_igraph(res["A_init"]),
            "AT": csr_to_igraph(res["A_final"]),
            "Ae0": csr_to_igraph(res["Ae_init"]),
            "AeT": csr_to_igraph(res["Ae_final"]),
        }
        for gname, g_ig in graphs.items():
            pred_a, res_a, _ = leiden_auto_graph(g_ig, ZT, seed)
            ma = metrics(y, pred_a, edges, comp)
            ro_rows.append(
                dict(
                    cohort="dlpfc_br5292",
                    donor=donor,
                    sample=p.stem,
                    seed=seed,
                    graph=gname,
                    protocol="auto_sil",
                    fallback="none",
                    selected_res=res_a,
                    raw_k=ma["k"],
                    **ma,
                )
            )
            pred_e, fb, res_e, raw_k = leiden_exact_k_graph(g_ig, ZT, k_true, seed)
            me = metrics(y, pred_e, edges, comp)
            ro_rows.append(
                dict(
                    cohort="dlpfc_br5292",
                    donor=donor,
                    sample=p.stem,
                    seed=seed,
                    graph=gname,
                    protocol="exact_k",
                    fallback=fb,
                    selected_res=res_e,
                    raw_k=raw_k,
                    **me,
                )
            )

        km_pred = KMeans(
            n_clusters=k_true, n_init=15, random_state=int(seed)
        ).fit_predict(ZT)
        mkm = metrics(y, km_pred, edges, comp)
        ro_rows.append(
            dict(
                cohort="dlpfc_br5292",
                donor=donor,
                sample=p.stem,
                seed=seed,
                graph="Z_T_kmeans",
                protocol="exact_k",
                fallback="none",
                selected_res=np.nan,
                raw_k=k_true,
                **mkm,
            )
        )

        embs = {
            "Initial": Z0,
            "REALM": ZT,
            "GraphPCA": np.asarray(gp),
            "PCA": PCA(n_components=20, random_state=seed).fit_transform(x),
        }
        for v in ("0.2", "0.8"):
            embs[f"BANKSY_{v}"] = np.fromfile(
                final_root / "refs" / p.stem / f"bank{v}_{seed}.bin"
            ).reshape(len(x), 20)
        for name, z in embs.items():
            for r, pred, sil in partitions(z, seed, grid):
                st_rows.append(
                    dict(
                        sample=p.stem,
                        donor=donor,
                        seed=seed,
                        method=name,
                        resolution=r,
                        sil=sil,
                        **metrics(y, pred, edges, comp),
                    )
                )

    df_ro = pd.DataFrame(ro_rows)
    df_st = pd.DataFrame(st_rows)
    save(df_ro, f_ro)
    save(df_st, f_st)
    print(f"DONE_BR5292_RS {p.stem}", flush=True)
    return df_ro, df_st


SENS_CONFIGS = [
    ("default", "default", "default", dict()),
    ("lam_low", "lam", "low", dict(lam=1.75)),
    ("lam_high", "lam", "high", dict(lam=7.0)),
    ("gamma_low", "gamma", "low", dict(gamma=0.04)),
    ("gamma_high", "gamma", "high", dict(gamma=0.16)),
    ("beta_low", "beta", "low", dict(beta=0.25)),
    ("beta_high", "beta", "high", dict(beta=1.0)),
    ("eta_e_low", "tilde_eta_e", "low", dict(tilde_eta_e=1.5)),
    ("eta_e_high", "tilde_eta_e", "high", dict(tilde_eta_e=6.0)),
    ("eta_s_low", "tilde_eta_s", "low", dict(tilde_eta_s=2.5)),
    ("eta_s_high", "tilde_eta_s", "high", dict(tilde_eta_s=10.0)),
    ("omega_low", "omega", "low", dict(omega=0.4)),
    ("omega_high", "omega", "high", dict(omega=0.8)),
]


def job_param_sensitivity(job):
    p, donor, _ = job
    out_dir = Path("parts_sens")
    out_dir.mkdir(exist_ok=True)
    dest = out_dir / f"{p.stem}_sens.tsv"
    if dest.exists():
        return pd.read_table(dest)

    x, xy, y, _ = load(job)
    edges = graph_edges(xy)
    comp = components(y, edges)
    cohort = (
        "HBRC1"
        if donor == "HBRC1"
        else (
            "DLPFC_Br5292"
            if donor == "Br5292"
            else ("DLPFC_noncal" if donor.startswith("Br") else "HER2st")
        )
    )
    rows = []

    for seed in seeds:
        for cfg_name, param_name, level, kw in SENS_CONFIGS:
            res = run_realm_diagnostic(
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
                **kw,
            )
            eq_e0 = edge_quality(res["Ae_init"], y)
            eq_eT = edge_quality(res["Ae_final"], y)
            eq_sT = edge_quality(res["As_final"], y)

            g_ig = _build_igraph_from_embedding(res["Z"])
            pred_a, res_a, _ = leiden_auto_graph(g_ig, res["Z"], seed)
            ma = metrics(y, pred_a, edges, comp)
            _, me = evaluate(res["Z"], y, seed, "leiden_exact_k", edges, comp)

            rows.append(
                dict(
                    cohort=cohort,
                    donor=donor,
                    sample=p.stem,
                    seed=seed,
                    config=cfg_name,
                    param=param_name,
                    level=level,
                    auroc_e0=eq_e0["auroc"],
                    auroc_e=eq_eT["auroc"],
                    delta_auroc_e=eq_eT["auroc"] - eq_e0["auroc"],
                    auprc_e=eq_eT["auprc"],
                    cross_e=eq_eT["cross"],
                    eff_e=eq_eT["eff"],
                    auroc_s=eq_sT["auroc"],
                    cross_s=eq_sT["cross"],
                    energy_init=res["energy_init"],
                    energy_final=res["energy_final"],
                    energy_monotone=int(res["energy_monotone"]),
                    max_pos_dE=res["max_pos_dE"],
                    n_iters_run=res["n_iters_run"],
                    n_accepted_rounds=res["n_accepted_rounds"],
                    n_step_rej=res["n_step_rej"],
                    n_edge_rej=res["n_edge_rej"],
                    cg_converged=int(res["cg_converged"]),
                    max_cg_res=res["max_cg_rel_residual"],
                    n_comp_init=res["n_components_init"],
                    n_comp_final=res["n_components_final"],
                    final_rel_z_change=res["final_rel_z_change"],
                    eta_e=res["eta_e"],
                    eta_s=res["eta_s"],
                    tau_p=res["tau_p"],
                    auto_res=res_a,
                    auto_k=ma["k"],
                    auto_macro=ma["macro"],
                    auto_ari=ma["ari"],
                    auto_strict12=ma["strict12"],
                    auto_island_iou=ma["island_iou"],
                    auto_split=ma["split"],
                    exact_k=me["k"],
                    exact_macro=me["macro"],
                    exact_ari=me["ari"],
                    exact_fallback=me["post"],
                )
            )
    df = pd.DataFrame(rows)
    save(df, dest)
    print(f"DONE_SENS {p.stem}", flush=True)
    return df


if __name__ == "__main__":
    all_jobs = list(inputs())
    assert len(all_jobs) == 21
    all_jobs.sort(key=lambda x: -x[0].stat().st_size)
    br_jobs = [j for j in all_jobs if j[1] == "Br5292"]
    assert len(br_jobs) == 4

    with ProcessPoolExecutor(max_workers=14, mp_context=get_context("spawn")) as pool:
        mech_outs = list(pool.map(job_mechanistic_and_frozen, all_jobs))
    save(
        pd.concat([o[0] for o in mech_outs if len(o[0])], ignore_index=True),
        Path("mech_scan.tsv"),
    )
    save(
        pd.concat([o[1] for o in mech_outs if len(o[1])], ignore_index=True),
        Path("mech_heads.tsv"),
    )
    save(
        pd.concat([o[2] for o in mech_outs if len(o[2])], ignore_index=True),
        Path("mech_edges.tsv"),
    )
    save(
        pd.concat([o[3] for o in mech_outs if len(o[3])], ignore_index=True),
        Path("mech_long30.tsv"),
    )
    save(
        pd.concat([o[4] for o in mech_outs if len(o[4])], ignore_index=True),
        Path("mech_stab.tsv"),
    )
    print("STAGE1_MECH_FROZEN_DONE", flush=True)

    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        rs_outs = list(pool.map(job_br5292_readout_structure, br_jobs))
    save(
        pd.concat([o[0] for o in rs_outs], ignore_index=True),
        Path("br5292_readout.tsv"),
    )
    save(
        pd.concat([o[1] for o in rs_outs], ignore_index=True),
        Path("br5292_structure.tsv"),
    )
    print("STAGE2_BR5292_RS_DONE", flush=True)

    with ProcessPoolExecutor(max_workers=14, mp_context=get_context("spawn")) as pool:
        sens_outs = list(pool.map(job_param_sensitivity, all_jobs))
    save(pd.concat(sens_outs, ignore_index=True), Path("param_sensitivity_all21.tsv"))
    print("ALL_SENSITIVITY_MECH_DONE", flush=True)
