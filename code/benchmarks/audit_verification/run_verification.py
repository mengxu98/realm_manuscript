from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import os
from types import SimpleNamespace
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import kruskal
from statsmodels.stats.multitest import multipletests
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from benchmark import save, seeds, evaluate, Run_GPCA
from score import graph_edges, components, metrics, cluster_embedding
from extension import heldout
from solver_ext import run_realm_diagnostic


def _run_hardprune_one(path_str):
    p = Path(path_str)
    adata = ad.read_h5ad(p)
    hv = np.asarray(adata.var["highly_variable"].values, dtype=bool)
    X_sub = adata.X[:, hv]
    X = np.asarray(
        X_sub.toarray() if sparse.issparse(X_sub) else X_sub, dtype=np.float64
    )
    xy = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    y = np.unique(adata.obs["domain"].astype(str).values, return_inverse=True)[1]
    tier = (
        str(adata.obs["tier"].iloc[0])
        if "tier" in adata.obs
        else ("tier3_ctrl" if "clean" in p.stem else "tier1_dev")
    )
    dataset = str(adata.obs["dataset"].iloc[0]) if "dataset" in adata.obs else p.stem
    donor = str(adata.obs["donor_id"].iloc[0]) if "donor_id" in adata.obs else p.stem
    edges = graph_edges(xy)
    comp = components(y, edges)

    rows = []
    for seed in seeds:
        for name, kw in [
            (
                "initial",
                dict(
                    max_iters=1, update_edges=False, update_basis=False, use_macro=False
                ),
            ),
            (
                "hard_prune",
                dict(
                    max_iters=8,
                    update_edges=False,
                    update_basis=False,
                    use_macro=False,
                    hard_prune_keep=0.7,
                ),
            ),
            (
                "full_adaptive",
                dict(
                    max_iters=8,
                    update_edges=True,
                    update_basis=True,
                    use_macro=True,
                    subspace_rank=3,
                    adaptive_rank=True,
                ),
            ),
        ]:
            res = run_realm_diagnostic(X, xy, seed=seed, n_jobs=2, **kw)
            for head in ("leiden_estimated_k", "leiden_exact_k", "gmm_oracle_k"):
                _, m = evaluate(res["Z"], y, seed, head, edges, comp)
                rows.append(
                    dict(
                        sample=p.stem,
                        tier=tier,
                        dataset=dataset,
                        donor=donor,
                        seed=seed,
                        method=name,
                        head=head,
                        energy_monotone=bool(res["energy_monotone"]),
                        cg_converged=bool(res["cg_converged"]),
                        n_comp_init=int(res["n_components_init"]),
                        n_comp_final=int(res["n_components_final"]),
                        energy_init=float(res["energy_init"]),
                        energy_final=float(res["energy_final"]),
                        **m,
                    )
                )
    print(f"DONE_HP {p.stem}", flush=True)
    return pd.DataFrame(rows)


def _run_cscc_one(row_dict):
    row = SimpleNamespace(**row_dict)
    bal_dir = Path(
        os.environ.get(
            "REALM_BALANCE_DIR",
            str(Path(__file__).resolve().parents[3] / "results/balance"),
        )
    )
    stem = row.sample
    d = bal_dir / "external" / stem
    with np.load(bal_dir / "scc" / f"{stem}.npz") as f:
        x, xy, h, img = [f[k] for k in ["x", "xy", "marker", "image"]]
    gp, _ = Run_GPCA(
        ad.AnnData(x - x.mean(0)),
        location=xy,
        platform="ST",
        n_components=20,
        mode="exact",
        _lambda=0.5,
    )
    i, j = graph_edges(xy)
    rows = []
    for seed in seeds:
        res_full = run_realm_diagnostic(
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
        )
        res_init = run_realm_diagnostic(
            x,
            xy,
            seed=seed,
            n_jobs=2,
            max_iters=1,
            update_edges=False,
            update_basis=False,
            use_macro=False,
        )
        res_fg = run_realm_diagnostic(
            x,
            xy,
            seed=seed,
            n_jobs=2,
            max_iters=100,
            energy_tol=1e-8,
            subspace_tol=1e-6,
            update_edges=False,
            update_basis=True,
            use_macro=False,
            single_cg_per_round=False,
        )
        res_eb = run_realm_diagnostic(
            x,
            xy,
            seed=seed,
            n_jobs=2,
            max_iters=8,
            update_edges=True,
            update_basis=True,
            use_macro=False,
        )
        res_c0 = run_realm_diagnostic(
            x,
            xy,
            seed=seed,
            n_jobs=2,
            max_iters=8,
            update_edges=True,
            update_basis=True,
            use_macro=True,
            subspace_rank=0,
            adaptive_rank=False,
        )
        embs = dict(
            REALM=res_full["Z"],
            Initial=res_init["Z"],
            FixedGraph_Conv=res_fg["Z"],
            EdgeBasis=res_eb["Z"],
            Centroid_r0=res_c0["Z"],
            PCA=PCA(n_components=20, random_state=seed).fit_transform(x),
            GraphPCA=np.asarray(gp),
            BANKSY_02=np.fromfile(d / f"bank0.2_{seed}.bin").reshape(len(x), 20),
            BANKSY_08=np.fromfile(d / f"bank0.8_{seed}.bin").reshape(len(x), 20),
        )
        p_auto_realm, _ = cluster_embedding(
            embs["REALM"], mode="leiden_estimated_k", seed=seed
        )
        k_target = int(len(np.unique(p_auto_realm)))
        for name, a in embs.items():
            p_auto, _ = cluster_embedding(a, mode="leiden_estimated_k", seed=seed)
            p_leiden_k, _ = cluster_embedding(
                a, mode="leiden_exact_k", n_clusters=k_target, seed=seed
            )
            p_km_k = KMeans(
                n_clusters=k_target, n_init=15, random_state=seed
            ).fit_predict(a)
            for head, g in [
                ("leiden_auto", p_auto),
                ("leiden_matched_k", p_leiden_k),
                ("kmeans_matched_k", p_km_k),
            ]:
                rows.append(
                    dict(
                        sample=stem,
                        donor=row.donor,
                        seed=seed,
                        method=name,
                        head=head,
                        k=int(len(np.unique(g))),
                        target_k=k_target,
                        cut=float((g[i] != g[j]).mean()),
                        marker=float(heldout(xy, h, g)),
                        image=float(heldout(xy, img, g)),
                    )
                )
    print(f"DONE_CSCC {stem}", flush=True)
    return pd.DataFrame(rows)


def _run_markers():
    proc = (
        Path(
            os.environ.get(
                "REALM_DATA_ROOT", str(Path(__file__).resolve().parents[3] / "data")
            )
        )
        / "processed"
    )
    panels = [
        (
            "HBRC1",
            proc / "tier1_dev/hbrc1_visium_blockA_sec1.h5ad",
            [
                "ERBB2",
                "EPCAM",
                "ESR1",
                "KRT8",
                "MUC1",
                "FASN",
                "CD74",
                "IGHG1",
                "PTPRC",
                "COL1A1",
            ],
        ),
        (
            "HER2_H1",
            proc / "tier2_ext_her2st/her2st_H1.h5ad",
            [
                "ERBB2",
                "ESR1",
                "KRT8",
                "KRT18",
                "KRT19",
                "MUC1",
                "FASN",
                "CD74",
                "IGHG1",
                "CD3D",
                "COL1A1",
                "FABP4",
            ],
        ),
    ]
    rows = []
    for ds_name, path, genes in panels:
        adata = ad.read_h5ad(path)
        hv = np.asarray(adata.var["highly_variable"].values, dtype=bool)
        X_all = np.asarray(
            adata.X.toarray() if sparse.issparse(adata.X) else adata.X, dtype=np.float64
        )
        X_hvg = X_all[:, hv]
        xy = np.asarray(adata.obsm["spatial"], dtype=np.float64)
        y = np.unique(adata.obs["domain"].astype(str).values, return_inverse=True)[1]
        k_true = int(len(np.unique(y)))
        var_names = list(adata.var_names)
        gp, _ = Run_GPCA(
            ad.AnnData(X_hvg - X_hvg.mean(0)),
            location=xy,
            platform="ST" if ds_name == "HER2_H1" else "Visium",
            n_components=20,
            mode="exact",
            _lambda=0.5,
        )
        for seed in seeds:
            embs = dict(
                initial=run_realm_diagnostic(
                    X_hvg,
                    xy,
                    seed=seed,
                    n_jobs=2,
                    max_iters=1,
                    update_edges=False,
                    update_basis=False,
                    use_macro=False,
                )["Z"],
                edge_basis=run_realm_diagnostic(
                    X_hvg,
                    xy,
                    seed=seed,
                    n_jobs=2,
                    max_iters=8,
                    update_edges=True,
                    update_basis=True,
                    use_macro=False,
                )["Z"],
                centroid_r0=run_realm_diagnostic(
                    X_hvg,
                    xy,
                    seed=seed,
                    n_jobs=2,
                    max_iters=8,
                    update_edges=True,
                    update_basis=True,
                    use_macro=True,
                    subspace_rank=0,
                    adaptive_rank=False,
                )["Z"],
                full_adaptive=run_realm_diagnostic(
                    X_hvg,
                    xy,
                    seed=seed,
                    n_jobs=2,
                    max_iters=8,
                    update_edges=True,
                    update_basis=True,
                    use_macro=True,
                    subspace_rank=3,
                    adaptive_rank=True,
                )["Z"],
                graphpca=np.asarray(gp),
            )
            for mname, Z in embs.items():
                pred, _ = cluster_embedding(
                    Z, mode="leiden_exact_k", n_clusters=k_true, seed=seed
                )
                pvals = []
                hs = []
                glist = []
                hv_flags = []
                for gname in genes:
                    if gname not in var_names:
                        continue
                    gi = var_names.index(gname)
                    expr = X_all[:, gi]
                    groups = [
                        expr[pred == c]
                        for c in np.unique(pred)
                        if np.sum(pred == c) > 0
                    ]
                    if len(groups) < 2 or np.allclose(expr, expr[0]):
                        H, pv = 0.0, 1.0
                    else:
                        H, pv = kruskal(*groups)
                    glist.append(gname)
                    hv_flags.append(bool(hv[gi]))
                    hs.append(float(H))
                    pvals.append(float(pv))
                qs = multipletests(pvals, method="fdr_bh")[1]
                for gname, is_hvg, H, pv, qv in zip(glist, hv_flags, hs, pvals, qs):
                    rows.append(
                        dict(
                            dataset=ds_name,
                            seed=seed,
                            method=mname,
                            gene=gname,
                            is_hvg=is_hvg,
                            kruskal_H=H,
                            p_value=pv,
                            fdr_q=float(qv),
                        )
                    )
    save(pd.DataFrame(rows), Path("marker_strict_nonhvg.tsv"))
    print("DONE_MARKERS", flush=True)


if __name__ == "__main__":
    proc = (
        Path(
            os.environ.get(
                "REALM_DATA_ROOT", str(Path(__file__).resolve().parents[3] / "data")
            )
        )
        / "processed"
    )
    hp_paths = sorted((proc / "tier1_dev").glob("*.h5ad")) + sorted(
        (proc / "tier3_locked_test_and_controls").glob("synthetic_syn_clean_*.h5ad")
    )
    assert len(hp_paths) == 10
    with ProcessPoolExecutor(max_workers=6, mp_context=get_context("spawn")) as pool:
        df_hp = pd.concat(
            list(pool.map(_run_hardprune_one, [str(p) for p in hp_paths])),
            ignore_index=True,
        )
    save(df_hp, Path("hard_prune_clean.tsv"))

    bal_dir = Path(
        os.environ.get(
            "REALM_BALANCE_DIR",
            str(Path(__file__).resolve().parents[3] / "results/balance"),
        )
    )
    cscc_jobs = pd.read_table(bal_dir / "prepare.tsv").to_dict("records")
    with ProcessPoolExecutor(max_workers=6, mp_context=get_context("spawn")) as pool:
        df_cscc = pd.concat(list(pool.map(_run_cscc_one, cscc_jobs)), ignore_index=True)
    save(df_cscc, Path("cscc_matched_leiden.tsv"))

    _run_markers()
    print("ALL_VERIFICATION_DONE", flush=True)
