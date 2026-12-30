"""Fair, faithful benchmark of Tessera (Stein et al., Nature Communications 2026)
against REALM and existing baselines across all 26 spatial sections (7 cohorts)
and the 2 whole-slide Xenium breast sections (272,513 cells).

Protocol:
- Use the same log-normalized HVG matrix and 20-D PCA embeddings as the
  original PCA and CellCharter baselines.
- Official korsunskylab/tessera (GetTiles with package defaults: smooth_emb=c(0,1),
  prune_thresh_quantile=0.99, prune_min_cells=1, projected bilateral gradient
  smoothing, DMT + agglomeration with max_npts=50, min_npts=5, alpha=1).
- Pruned isolated cells are retained as singleton tiles (matching GetTiles.Seurat
  default add.isolated.cells=TRUE) so 100% of spots/cells are evaluated.
- Downstream clustering follows Tessera's official vignette (vignette_basic.Rmd):
  cluster tile-level mean embeddings (aggs$pcs) using the exact same G5 UMAP
  fuzzy 15-NN Leiden (auto & exact-K), G1 global-bandwidth 15-NN Leiden,
  diagonal GMM and k-means functions from g5_protocol.py, then map tile domain
  labels back to constituent cells/spots and score identically via score.metrics.
"""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import os
import subprocess
import sys
import time
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.special import entr
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_environment import feature_mask
from g5_protocol import (
    build_graphs_from_embedding,
    leiden_auto_unified,
    leiden_exact_unified,
    oracle_labels,
)


warnings.filterwarnings("ignore")

SEEDS = (11, 19, 29, 41, 53)

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
DATA_ROOT = Path(os.environ.get("REALM_DATA_ROOT", REPO_ROOT / "data"))
RSCRIPT = os.environ.get("TESSERA_RSCRIPT", "Rscript")
R_LIB = os.environ.get("TESSERA_R_LIB", "")
R_WORKER = HERE / "run_tessera_single.R"


def get_sample_specs(include_wholeslide=False):
    p = DATA_ROOT / "processed"
    specs = []
    # DLPFC 12 sections
    dlpfc_donors = {
        "151507": ("DLPFC_cal", "Br5292", "tier1_dev"),
        "151508": ("DLPFC_cal", "Br5292", "tier1_dev"),
        "151509": ("DLPFC_cal", "Br5292", "tier1_dev"),
        "151510": ("DLPFC_cal", "Br5292", "tier1_dev"),
        "151669": ("DLPFC_noncal", "Br5595", "tier2_heldout_validation"),
        "151670": ("DLPFC_noncal", "Br5595", "tier2_heldout_validation"),
        "151671": ("DLPFC_noncal", "Br5595", "tier2_heldout_validation"),
        "151672": ("DLPFC_noncal", "Br5595", "tier2_heldout_validation"),
        "151673": ("DLPFC_noncal", "Br8100", "tier2_heldout_validation"),
        "151674": ("DLPFC_noncal", "Br8100", "tier2_heldout_validation"),
        "151675": ("DLPFC_noncal", "Br8100", "tier2_heldout_validation"),
        "151676": ("DLPFC_noncal", "Br8100", "tier2_heldout_validation"),
    }
    for sid, (cohort, donor, sub) in sorted(dlpfc_donors.items()):
        specs.append(
            (
                f"maynard_dlpfc_{sid}",
                cohort,
                donor,
                str(p / sub / f"maynard_dlpfc_{sid}.h5ad"),
            )
        )

    # HBRC1
    specs.append(
        (
            "hbrc1_visium_blockA_sec1",
            "HBRC1",
            "HBRC1",
            str(p / "tier1_dev/hbrc1_visium_blockA_sec1.h5ad"),
        )
    )

    # HER2st 8 patients
    for pid, fname in [
        ("HER2_A", "her2st_A1"),
        ("HER2_B", "her2st_B1"),
        ("HER2_C", "her2st_C1"),
        ("HER2_D", "her2st_D1"),
        ("HER2_E", "her2st_E1"),
        ("HER2_F", "her2st_F1"),
        ("HER2_G", "her2st_G2"),
        ("HER2_H", "her2st_H1"),
    ]:
        specs.append(
            (fname, "HER2st", pid, str(p / "tier2_ext_her2st" / f"{fname}.h5ad"))
        )

    # Cross-platform 5 sections
    specs.extend(
        [
            (
                "starmap_visual_cortex",
                "STARmap",
                "STARmap",
                str(p / "tier3_ext_crossplatform/starmap_mouse_visual_cortex_by3.h5ad"),
            ),
            (
                "mouse_brain_ant1",
                "MouseBrain",
                "MouseBrain",
                str(p / "tier3_ext_new_cohorts/mouse_brain_ant1.h5ad"),
            ),
            (
                "melanoma_thrane",
                "Melanoma",
                "Melanoma",
                str(p / "tier3_ext_new_cohorts/melanoma_thrane.h5ad"),
            ),
            (
                "xenium_rep1_roi",
                "XeniumROI",
                "Xenium_Rep1",
                str(p / "tier3_ext_xenium_breast/xenium_rep1_tumor_roi.h5ad"),
            ),
            (
                "xenium_rep2_roi",
                "XeniumROI",
                "Xenium_Rep2",
                str(p / "tier3_ext_xenium_breast/xenium_rep2_tumor_roi.h5ad"),
            ),
        ]
    )

    if include_wholeslide:
        specs.extend(
            [
                (
                    "xenium_rep1_ws",
                    "XeniumWhole",
                    "Xenium_Rep1",
                    str(p / "tier3_ext_xenium_breast/xenium_rep1_ws.h5ad"),
                ),
                (
                    "xenium_rep2_ws",
                    "XeniumWhole",
                    "Xenium_Rep2",
                    str(p / "tier3_ext_xenium_breast/xenium_rep2_ws.h5ad"),
                ),
            ]
        )
    return specs


# --- Exact metrics from code/benchmarks/region_recovery/score.py ---


def graph_edges(coords):
    kd = cKDTree(coords)
    step = np.median(kd.query(coords, k=2)[0][:, 1])
    if step <= 0:
        raise ValueError("Invalid spatial spacing")
    return kd.query_pairs(1.35 * step, output_type="ndarray").T


def components(y, edges):
    i, j = edges
    k = y[i] == y[j]
    A = sparse.coo_matrix((np.ones(k.sum()), (i[k], j[k])), shape=(len(y), len(y)))
    return sparse.csgraph.connected_components(A, directed=False)[1]


def table(y, p):
    m = int(p.max()) + 1
    return np.bincount(
        y.astype(np.int64) * m + p, minlength=(int(y.max()) + 1) * m
    ).reshape(-1, m)


def _mean(x):
    return float(np.mean(x)) if len(x) else np.nan


def metrics(y, p, edges=None, comp=None):
    _, p = np.unique(p, return_inverse=True)
    t = table(y, p)
    sizes = t.sum(1)
    n = len(y)
    a, b = linear_sum_assignment(-t.T)
    f = np.zeros(len(sizes))
    f[b] = 2 * t[b, a] / (sizes[b] + t.sum(0)[a])
    small = sizes <= 0.12 * n
    h = entr(t / n).sum()
    split = h - entr(sizes / n).sum()
    merge = h - entr(t.sum(0) / n).sum()
    res = dict(
        k=int(t.shape[1]),
        k_true=int(len(sizes)),
        k_error=int(abs(len(sizes) - t.shape[1])),
        macro=float(f.mean()),
        ari=float(adjusted_rand_score(y, p)),
        nmi=float(normalized_mutual_info_score(y, p)),
        strict12=_mean(f[small]),
        split=float(split),
        merge=float(merge),
    )
    if edges is not None and comp is not None:
        u = table(comp, components(p, edges))
        counts = u.sum(1)
        keep = (counts >= 5) & (counts <= 0.05 * n)
        iou = (
            (u[keep] / (counts[keep, None] + u.sum(0)[None, :] - u[keep])).max(axis=1)
            if keep.any()
            else np.array([])
        )
        i, j = edges
        cut_y, cut_p = y[i] != y[j], p[i] != p[j]
        denom = cut_y.sum() + cut_p.sum()
        res.update(
            island_iou=_mean(iou),
            cut_f1=float(2 * (cut_y & cut_p).sum() / denom) if denom else 1.0,
            false_cut=_mean(cut_p[~cut_y]),
            missed_cut=_mean(~cut_p[cut_y]),
        )
    else:
        res.update(
            island_iou=np.nan, cut_f1=np.nan, false_cut=np.nan, missed_cut=np.nan
        )
    return res


def build_graphs_g1_g5(Z, seed=11, k=15):
    graphs = build_graphs_from_embedding(Z, seed, k)
    return {name: graphs[name] for name in ("G1_global_avg", "G5_umap_fuzzy")}


def tile_purity(y, cell_tile):
    n = len(y)
    correct = 0
    for tid in np.unique(cell_tile):
        ys = y[cell_tile == tid]
        _, cnts = np.unique(ys, return_counts=True)
        correct += int(cnts.max())
    return float(correct) / float(n)


def run_sample(task):
    (
        sample,
        cohort,
        donor,
        path_str,
        out_root_str,
        max_npts,
        min_npts,
        seed_list,
        skip_spatial_edges,
    ) = task
    out_root = Path(out_root_str)
    tag = f"max{max_npts}_min{min_npts}"
    sample_out = out_root / "per_sample_g5_strict" / f"{sample}_{tag}.tsv"
    if sample_out.exists():
        return pd.read_table(sample_out)

    a = ad.read_h5ad(path_str)
    hv = feature_mask(a)
    Xm = a.X[:, hv]
    x = np.asarray(
        Xm.toarray() if sparse.issparse(Xm) else Xm, dtype=np.float64, order="C"
    )
    xy = np.asarray(a.obsm["spatial"], dtype=np.float64)
    y = np.unique(a.obs["domain"].astype(str).values, return_inverse=True)[1]
    n = len(y)
    k_target = int(len(np.unique(y)))

    edges, comp = (
        (None, None)
        if skip_spatial_edges
        else (graph_edges(xy), components(y, graph_edges(xy)))
    )
    if not skip_spatial_edges:
        edges = graph_edges(xy)
        comp = components(y, edges)

    rows = []
    for seed in seed_list:
        work = out_root / "work" / f"{sample}_{tag}_s{seed}"
        work.mkdir(parents=True, exist_ok=True)

        t_pca0 = time.perf_counter()
        pcs = (
            PCA(n_components=20, random_state=int(seed))
            .fit_transform(x)
            .astype(np.float64, order="C")
        )
        pca_s = time.perf_counter() - t_pca0

        np.savetxt(work / "coords.tsv", xy, fmt="%.10g")
        pcs.tofile(work / "emb.bin")

        cmd = [
            RSCRIPT,
            "--vanilla",
            str(R_WORKER),
            str(work),
            str(n),
            str(pcs.shape[1]),
            str(seed),
            str(max_npts),
            str(min_npts),
            str(work),
            R_LIB,
        ]
        r_env = os.environ.copy()
        r_env.update(
            {
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "R_DATATABLE_NUM_THREADS": "1",
            }
        )
        t_r0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, env=r_env)
        wall_r_s = time.perf_counter() - t_r0
        if proc.returncode != 0:
            raise RuntimeError(
                f"Tessera failed on {sample} seed={seed}:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
            )

        meta = pd.read_table(work / "meta.tsv").iloc[0]
        n_tiles = int(meta["n_tiles_total"])
        n_tiles_core = int(meta["n_tiles_core"])
        n_pruned = int(meta["n_pruned"])
        d_out = int(meta["d_out"])
        fit_s = float(meta["fit_s"])

        cell_tile = np.fromfile(work / "cell_tile.bin", dtype=np.int32)
        tile_pcs = np.fromfile(work / "tile_pcs.bin", dtype=np.float64).reshape(
            n_tiles, d_out
        )
        assert (
            len(cell_tile) == n and cell_tile.min() >= 0 and cell_tile.max() < n_tiles
        )

        purity = tile_purity(y, cell_tile)
        med_tile_sz = float(np.median(np.bincount(cell_tile)))

        # Cluster tiles (Tessera's official documented workflow) and map labels to cells
        t_g0 = time.perf_counter()
        graphs = build_graphs_g1_g5(tile_pcs, seed=seed, k=15)
        graph_s = time.perf_counter() - t_g0

        method_label = f"Tessera_tile_{tag}"
        base = dict(
            sample=sample,
            cohort=cohort,
            donor=donor,
            seed=seed,
            method=method_label,
            n_cells=n,
            k_true=k_target,
            n_tiles=n_tiles,
            n_tiles_core=n_tiles_core,
            n_pruned=n_pruned,
            med_tile_size=med_tile_sz,
            tile_purity=purity,
            pca_s=pca_s,
            fit_s=fit_s,
            wall_r_s=wall_r_s,
            graph_s=graph_s,
        )

        for gname, g in graphs.items():
            tc0 = time.perf_counter()
            pt_auto, res_auto, sil_auto = leiden_auto_unified(g, tile_pcs, seed)
            tc_auto = time.perf_counter() - tc0
            p_cell_auto = pt_auto[cell_tile]
            ma = metrics(y, p_cell_auto, edges, comp)
            rows.append(
                dict(
                    **base,
                    graph=gname,
                    protocol="auto_leiden",
                    macro=ma["macro"],
                    ari=ma["ari"],
                    nmi=ma["nmi"],
                    strict12=ma["strict12"],
                    n_clusters=ma["k"],
                    raw_k=int(len(np.unique(pt_auto))),
                    res=res_auto,
                    sil=sil_auto,
                    post="none",
                    cluster_s=tc_auto,
                    split=ma["split"],
                    merge=ma["merge"],
                    false_cut=ma["false_cut"],
                    missed_cut=ma["missed_cut"],
                    cut_f1=ma["cut_f1"],
                    island_iou=ma["island_iou"],
                )
            )

            tc0 = time.perf_counter()
            pt_ex, post_ex, res_ex, raw_k = leiden_exact_unified(
                g, tile_pcs, k_target, seed
            )
            tc_ex = time.perf_counter() - tc0
            p_cell_ex = pt_ex[cell_tile]
            me = metrics(y, p_cell_ex, edges, comp)
            rows.append(
                dict(
                    **base,
                    graph=gname,
                    protocol="exact_leiden",
                    macro=me["macro"],
                    ari=me["ari"],
                    nmi=me["nmi"],
                    strict12=me["strict12"],
                    n_clusters=me["k"],
                    raw_k=raw_k,
                    res=res_ex,
                    sil=np.nan,
                    post=post_ex,
                    cluster_s=tc_ex,
                    split=me["split"],
                    merge=me["merge"],
                    false_cut=me["false_cut"],
                    missed_cut=me["missed_cut"],
                    cut_f1=me["cut_f1"],
                    island_iou=me["island_iou"],
                )
            )

        # GMM & k-means on tiles (clamped if n_tiles < k_target)
        k_eff = min(k_target, n_tiles)
        tc0 = time.perf_counter()
        pt_gmm = oracle_labels(tile_pcs, k_eff, seed, "gmm_oracle_k")
        tc_gmm = time.perf_counter() - tc0
        mg = metrics(y, pt_gmm[cell_tile], edges, comp)
        rows.append(
            dict(
                **base,
                graph="none",
                protocol="gmm_oracle_k",
                macro=mg["macro"],
                ari=mg["ari"],
                nmi=mg["nmi"],
                strict12=mg["strict12"],
                n_clusters=mg["k"],
                raw_k=k_eff,
                res=np.nan,
                sil=np.nan,
                post="tile_cap" if k_eff < k_target else "none",
                cluster_s=tc_gmm,
                split=mg["split"],
                merge=mg["merge"],
                false_cut=mg["false_cut"],
                missed_cut=mg["missed_cut"],
                cut_f1=mg["cut_f1"],
                island_iou=mg["island_iou"],
            )
        )

        tc0 = time.perf_counter()
        pt_km = oracle_labels(tile_pcs, k_eff, seed, "kmeans_oracle_k")
        tc_km = time.perf_counter() - tc0
        mk = metrics(y, pt_km[cell_tile], edges, comp)
        rows.append(
            dict(
                **base,
                graph="none",
                protocol="kmeans_oracle_k",
                macro=mk["macro"],
                ari=mk["ari"],
                nmi=mk["nmi"],
                strict12=mk["strict12"],
                n_clusters=mk["k"],
                raw_k=k_eff,
                res=np.nan,
                sil=np.nan,
                post="tile_cap" if k_eff < k_target else "none",
                cluster_s=tc_km,
                split=mk["split"],
                merge=mk["merge"],
                false_cut=mk["false_cut"],
                missed_cut=mk["missed_cut"],
                cut_f1=mk["cut_f1"],
                island_iou=mk["island_iou"],
            )
        )

        # Clean up large temporary binary files after scoring
        for tmpf in ("coords.tsv", "emb.bin", "cell_tile.bin", "tile_pcs.bin"):
            fp = work / tmpf
            if fp.exists():
                fp.unlink()

    df = pd.DataFrame(rows)
    sample_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = sample_out.with_suffix(".tmp")
    df.to_csv(tmp, sep="\t", index=False, float_format="%.10g")
    tmp.replace(sample_out)
    print(
        f"DONE {sample} ({cohort}, {tag}): tiles={df['n_tiles'].mean():.1f}, purity={df['tile_purity'].mean():.3f}, "
        f"G5_auto={df[(df.graph == 'G5_umap_fuzzy') & (df.protocol == 'auto_leiden')]['macro'].mean():.3f}, "
        f"G5_ex={df[(df.graph == 'G5_umap_fuzzy') & (df.protocol == 'exact_leiden')]['macro'].mean():.3f}, "
        f"fit_s={df['fit_s'].mean():.2f}s",
        flush=True,
    )
    return df


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    out_root = (
        Path(sys.argv[2])
        if len(sys.argv) > 2
        else (REPO_ROOT / "results" / "tessera_comparison")
    )
    out_root.mkdir(parents=True, exist_ok=True)

    if mode == "smoke":
        specs = [
            s
            for s in get_sample_specs(include_wholeslide=False)
            if s[0]
            in (
                "xenium_rep1_roi",
                "starmap_visual_cortex",
                "maynard_dlpfc_151673",
                "melanoma_thrane",
            )
        ]
        tasks = [
            (s[0], s[1], s[2], s[3], str(out_root), 50, 5, (11,), False) for s in specs
        ]
        dfs = [run_sample(t) for t in tasks]
        df = pd.concat(dfs, ignore_index=True)
        df.to_csv(
            out_root / "tessera_smoke.tsv", sep="\t", index=False, float_format="%.10g"
        )
    elif mode == "core26":
        specs = get_sample_specs(include_wholeslide=False)
        tasks = [
            (s[0], s[1], s[2], s[3], str(out_root), 50, 5, SEEDS, False) for s in specs
        ]
        with ProcessPoolExecutor(
            max_workers=6, mp_context=get_context("spawn")
        ) as pool:
            dfs = list(pool.map(run_sample, tasks))
        df = pd.concat(dfs, ignore_index=True)
        df.to_csv(
            out_root / "tessera_26sections_default.tsv",
            sep="\t",
            index=False,
            float_format="%.10g",
        )
        print(f"SAVED tessera_26sections_default.tsv ({len(df)} rows)", flush=True)
    elif mode == "fine_tiles":
        # Sensitivity check with finer tile granularity (max_npts=15, min_npts=3)
        # to verify whether small spot arrays benefit from smaller tiles than default 50.
        specs = get_sample_specs(include_wholeslide=False)
        tasks = [
            (s[0], s[1], s[2], s[3], str(out_root), 15, 3, SEEDS, False) for s in specs
        ]
        with ProcessPoolExecutor(
            max_workers=6, mp_context=get_context("spawn")
        ) as pool:
            dfs = list(pool.map(run_sample, tasks))
        df = pd.concat(dfs, ignore_index=True)
        df.to_csv(
            out_root / "tessera_26sections_fine15.tsv",
            sep="\t",
            index=False,
            float_format="%.10g",
        )
        print(f"SAVED tessera_26sections_fine15.tsv ({len(df)} rows)", flush=True)
    elif mode == "wholeslide":
        specs = [
            s
            for s in get_sample_specs(include_wholeslide=True)
            if s[1] == "XeniumWhole"
        ]
        tasks = [
            (s[0], s[1], s[2], s[3], str(out_root), 50, 5, (11, 19, 29), True)
            for s in specs
        ]
        dfs = [run_sample(t) for t in tasks]
        df = pd.concat(dfs, ignore_index=True)
        df.to_csv(
            out_root / "tessera_wholeslide_xenium.tsv",
            sep="\t",
            index=False,
            float_format="%.10g",
        )
        print(f"SAVED tessera_wholeslide_xenium.tsv ({len(df)} rows)", flush=True)
    else:
        raise ValueError(f"Unknown mode: {mode}")


if __name__ == "__main__":
    main()
