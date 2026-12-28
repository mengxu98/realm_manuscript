from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, adjusted_rand_score

from benchmark import inputs, load, save, seeds, evaluate
from score import grid, legacy, partitions, graph_edges, components, metrics
from solver_ext import run_realm_diagnostic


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


def run_section(job):
    p, donor, _ = job
    out_dir = Path("parts_mech")
    out_dir.mkdir(exist_ok=True)
    f_scan = out_dir / f"{p.stem}_scan.tsv"
    f_heads = out_dir / f"{p.stem}_heads.tsv"
    f_edges = out_dir / f"{p.stem}_edges.tsv"
    f_long = out_dir / f"{p.stem}_long.tsv"
    if f_scan.exists() and f_heads.exists() and f_edges.exists() and f_long.exists():
        return (
            pd.read_table(f_scan),
            pd.read_table(f_heads),
            pd.read_table(f_edges),
            pd.read_table(f_long),
        )

    x, xy, y, _ = load(job)
    edges = graph_edges(xy)
    comp = components(y, edges)
    is_dev = donor in ("HBRC1", "Br5292")

    scan_rows = []
    head_rows = []
    edge_rows = []
    long_rows = []
    auto_preds = {}

    for seed in seeds:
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
                "initial",
                dict(
                    max_iters=1, update_edges=False, update_basis=False, use_macro=False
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

        if not is_dev:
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
    method_names = sorted({k[0] for k in auto_preds})
    for name in method_names:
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
    save(pd.DataFrame(stab_rows), out_dir / f"{p.stem}_stab.tsv")

    df_scan = pd.DataFrame(scan_rows)
    df_heads = pd.DataFrame(head_rows)
    df_edges = pd.DataFrame(edge_rows)
    df_long = pd.DataFrame(long_rows)
    save(df_scan, f_scan)
    save(df_heads, f_heads)
    save(df_edges, f_edges)
    save(df_long, f_long)
    print(f"DONE_MECH {p.stem}", flush=True)
    return df_scan, df_heads, df_edges, df_long


if __name__ == "__main__":
    jobs = [j for j in inputs() if j[1] != "Br5292"]
    assert len(jobs) == 17
    jobs.sort(key=lambda x: -x[0].stat().st_size)
    with ProcessPoolExecutor(max_workers=8, mp_context=get_context("spawn")) as pool:
        outs = list(pool.map(run_section, jobs))
    save(pd.concat([o[0] for o in outs], ignore_index=True), Path("mech_scan.tsv"))
    save(pd.concat([o[1] for o in outs], ignore_index=True), Path("mech_heads.tsv"))
    save(pd.concat([o[2] for o in outs], ignore_index=True), Path("mech_edges.tsv"))
    save(pd.concat([o[3] for o in outs], ignore_index=True), Path("mech_long30.tsv"))
    stabs = [pd.read_table(Path("parts_mech") / f"{j[0].stem}_stab.tsv") for j in jobs]
    save(pd.concat(stabs, ignore_index=True), Path("mech_stability.tsv"))
    print("ALL_MECHANISTIC_DONE", flush=True)
