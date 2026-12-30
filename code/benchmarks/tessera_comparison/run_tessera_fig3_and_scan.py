"""Export Tessera Fig. 3a-c median-F1 Hungarian-aligned spatial partitions
(HBRC1, HER2_H1, DLPFC_151673) AND run the 12-resolution Leiden structure scan
across the 16 non-calibration core sections (10 donors, 5 seeds) for Fig. 3f.
"""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import json
import os
import subprocess
import sys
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
    silhouette_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_environment import feature_mask
from g5_protocol import SCAN_GRID, fuzzy_graph, partition, predict

warnings.filterwarnings("ignore")

SEEDS = (11, 19, 29, 41, 53)

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
DATA_ROOT = Path(os.environ.get("REALM_DATA_ROOT", REPO_ROOT / "data"))
RSCRIPT = os.environ.get("TESSERA_RSCRIPT", "Rscript")
R_LIB = os.environ.get("TESSERA_R_LIB", "")
R_WORKER = HERE / "run_tessera_single.R"


def graph_edges(coords):
    kd = cKDTree(coords)
    step = np.median(kd.query(coords, k=2)[0][:, 1])
    return kd.query_pairs(1.35 * step, output_type="ndarray").T


def components(y, edges):
    i, j = edges
    k = y[i] == y[j]
    A = sparse.coo_matrix((np.ones(k.sum()), (i[k], j[k])), shape=(len(y), len(y)))
    return sparse.csgraph.connected_components(A, directed=False)[1]


def _table(y, p):
    m = int(p.max()) + 1
    return np.bincount(
        y.astype(np.int64) * m + p, minlength=(int(y.max()) + 1) * m
    ).reshape(-1, m)


def _mean(x):
    return float(np.mean(x)) if len(x) else np.nan


def metrics_full(y, p, edges, comp):
    _, p = np.unique(p, return_inverse=True)
    t = _table(y, p)
    sizes = t.sum(1)
    n = len(y)
    a, b = linear_sum_assignment(-t.T)
    f = np.zeros(len(sizes))
    f[b] = 2 * t[b, a] / (sizes[b] + t.sum(0)[a])
    small = sizes <= 0.12 * n
    h = entr(t / n).sum()
    split = h - entr(sizes / n).sum()
    merge = h - entr(t.sum(0) / n).sum()
    large = sizes >= 0.25 * n
    u = _table(comp, components(p, edges))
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
    return dict(
        k=int(t.shape[1]),
        k_true=int(len(sizes)),
        macro=float(f.mean()),
        ari=float(adjusted_rand_score(y, p)),
        nmi=float(normalized_mutual_info_score(y, p)),
        strict12=_mean(f[small]),
        rare5=_mean(f[sizes <= 0.05 * n]),
        island_iou=_mean(iou),
        split=float(split),
        merge=float(merge),
        large_kept=_mean(t.max(1)[large] / sizes[large]),
        cut_f1=float(2 * (cut_y & cut_p).sum() / denom) if denom else 1.0,
        false_cut=_mean(cut_p[~cut_y]),
        missed_cut=_mean(~cut_p[cut_y]),
    )


def hungarian_align(y, p):
    _, p = np.unique(p, return_inverse=True)
    t = _table(y, p)
    a, b = linear_sum_assignment(-t.T)
    remap = {int(col): int(row) for col, row in zip(a, b)}
    next_id = int(y.max()) + 1
    out = np.empty_like(p)
    for col in range(t.shape[1]):
        if col in remap:
            out[p == col] = remap[col]
        else:
            out[p == col] = next_id
            next_id += 1
    return out


def run_tessera_r(xy, pcs, seed, work_dir, max_npts=50, min_npts=5):
    work_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(work_dir / "coords.tsv", xy, fmt="%.10g")
    pcs.astype(np.float64, order="C").tofile(work_dir / "emb.bin")
    cmd = [
        RSCRIPT,
        "--vanilla",
        str(R_WORKER),
        str(work_dir),
        str(len(xy)),
        str(pcs.shape[1]),
        str(seed),
        str(max_npts),
        str(min_npts),
        str(work_dir),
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
    proc = subprocess.run(cmd, capture_output=True, text=True, env=r_env)
    if proc.returncode != 0:
        raise RuntimeError(f"Tessera failed: {proc.stderr}")
    meta = pd.read_table(work_dir / "meta.tsv").iloc[0]
    n_tiles = int(meta["n_tiles_total"])
    d_out = int(meta["d_out"])
    cell_tile = np.fromfile(work_dir / "cell_tile.bin", dtype=np.int32)
    tile_pcs = np.fromfile(work_dir / "tile_pcs.bin", dtype=np.float64).reshape(
        n_tiles, d_out
    )
    for f in ("coords.tsv", "emb.bin", "cell_tile.bin", "tile_pcs.bin"):
        (work_dir / f).unlink(missing_ok=True)
    return cell_tile, tile_pcs


def process_scan_sample(task):
    sample, donor, path_str, out_root_str = task
    out_root = Path(out_root_str)
    a = ad.read_h5ad(path_str)
    hv = feature_mask(a)
    Xm = a.X[:, hv]
    x = np.asarray(
        Xm.toarray() if sparse.issparse(Xm) else Xm, dtype=np.float64, order="C"
    )
    xy = np.asarray(a.obsm["spatial"], dtype=np.float64)
    y = np.unique(a.obs["domain"].astype(str).values, return_inverse=True)[1]
    edges = graph_edges(xy)
    comp = components(y, edges)

    rows = []
    for seed in SEEDS:
        pcs = PCA(n_components=20, random_state=int(seed)).fit_transform(x)
        cell_tile, tile_pcs = run_tessera_r(
            xy, pcs, seed, out_root / "work_scan" / f"{sample}_s{seed}"
        )
        g = fuzzy_graph(tile_pcs, seed=seed)
        n_t = len(tile_pcs)
        sub = (
            np.random.default_rng(int(seed)).choice(n_t, 2000, replace=False)
            if n_t > 2000
            else np.arange(n_t)
        )
        for res in SCAN_GRID:
            pt = partition(g, res, seed)
            nu = len(np.unique(pt[sub]))
            sil = (
                float(silhouette_score(tile_pcs[sub], pt[sub], metric="cosine"))
                if (1 < nu < len(sub))
                else -1.5
            )
            p_cell = pt[cell_tile]
            m = metrics_full(y, p_cell, edges, comp)
            rows.append(
                dict(
                    sample=sample,
                    donor=donor,
                    seed=seed,
                    method="Tessera",
                    resolution=float(res),
                    sil=sil,
                    path_sil=np.nan,
                    **m,
                )
            )
    print(f"SCAN_DONE {sample} ({len(rows)} rows)", flush=True)
    return pd.DataFrame(rows)


def export_fig3_viz(out_root: Path):
    p = DATA_ROOT / "processed"
    fig3_specs = [
        ("HBRC1", str(p / "tier1_dev/hbrc1_visium_blockA_sec1.h5ad"), "leiden_exact_k"),
        ("HER2_H1", str(p / "tier2_ext_her2st/her2st_H1.h5ad"), "leiden_exact_k"),
        (
            "DLPFC_151673",
            str(p / "tier2_heldout_validation/maynard_dlpfc_151673.h5ad"),
            "gmm_oracle_k",
        ),
    ]
    arrays = {}
    meta = {}
    for tag, path_str, head in fig3_specs:
        a = ad.read_h5ad(path_str)
        hv = feature_mask(a)
        Xm = a.X[:, hv]
        x = np.asarray(
            Xm.toarray() if sparse.issparse(Xm) else Xm, dtype=np.float64, order="C"
        )
        xy = np.asarray(a.obsm["spatial"], dtype=np.float64)
        y = np.unique(a.obs["domain"].astype(str).values, return_inverse=True)[1]
        k_target = int(len(np.unique(y)))
        edges = graph_edges(xy)
        comp = components(y, edges)

        seed_preds = {}
        f1s, aris, nmis = [], [], []
        for seed in SEEDS:
            pcs = PCA(n_components=20, random_state=int(seed)).fit_transform(x)
            cell_tile, tile_pcs = run_tessera_r(
                xy, pcs, seed, out_root / "work_viz" / f"{tag}_s{seed}"
            )
            mode = "exact_leiden" if head == "leiden_exact_k" else "gmm_oracle_k"
            g = fuzzy_graph(tile_pcs, seed=seed) if mode == "exact_leiden" else None
            pt = predict(tile_pcs, g, mode, seed, k_target)[0]
            p_cell = pt[cell_tile]
            m = metrics_full(y, p_cell, edges, comp)
            seed_preds[seed] = (
                m["macro"],
                m["ari"],
                m["nmi"],
                hungarian_align(y, p_cell),
            )
            f1s.append(m["macro"])
            aris.append(m["ari"])
            nmis.append(m["nmi"])

        ordered = sorted(SEEDS, key=lambda s: seed_preds[s][0])
        med_seed = ordered[len(ordered) // 2]
        med_f1, med_ari, med_nmi, aligned_pred = seed_preds[med_seed]
        arrays[f"{tag}__Tessera__pred"] = aligned_pred.astype(np.int32)
        arrays[f"{tag}__y_true"] = y.astype(np.int32)
        arrays[f"{tag}__coords"] = xy.astype(np.float64)
        meta[tag] = dict(
            head=head,
            med_seed=int(med_seed),
            med_macro_f1=float(med_f1),
            med_ari=float(med_ari),
            mean_macro_f1=float(np.mean(f1s)),
            sd_macro_f1=float(np.std(f1s, ddof=1)),
            mean_ari=float(np.mean(aris)),
            sd_ari=float(np.std(aris, ddof=1)),
            mean_nmi=float(np.mean(nmis)),
            sd_nmi=float(np.std(nmis, ddof=1)),
        )
        print(
            f"VIZ_DONE {tag} ({head}): F1={np.mean(f1s):.3f}+-{np.std(f1s, ddof=1):.3f} (med_seed={med_seed})",
            flush=True,
        )

    np.savez_compressed(out_root / "tessera_fig3_viz.npz", **arrays)
    (out_root / "tessera_fig3_viz_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n"
    )


def main():
    out_root = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else (REPO_ROOT / "results" / "tessera_comparison")
    )
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Export Fig. 3a-c viz partitions
    export_fig3_viz(out_root)

    # 2. Run 12-resolution structure scan across 16 non-cal core sections
    p = DATA_ROOT / "processed"
    scan_specs = []
    for sid, donor in [
        ("151669", "Br5595"),
        ("151670", "Br5595"),
        ("151671", "Br5595"),
        ("151672", "Br5595"),
        ("151673", "Br8100"),
        ("151674", "Br8100"),
        ("151675", "Br8100"),
        ("151676", "Br8100"),
    ]:
        scan_specs.append(
            (
                f"maynard_dlpfc_{sid}",
                donor,
                str(p / f"tier2_heldout_validation/maynard_dlpfc_{sid}.h5ad"),
                str(out_root),
            )
        )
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
        scan_specs.append(
            (fname, pid, str(p / f"tier2_ext_her2st/{fname}.h5ad"), str(out_root))
        )

    with ProcessPoolExecutor(max_workers=6, mp_context=get_context("spawn")) as pool:
        dfs = list(pool.map(process_scan_sample, scan_specs))
    df = pd.concat(dfs, ignore_index=True)
    cols = "sample donor seed method resolution sil path_sil k k_true macro ari strict12 rare5 island_iou split merge large_kept false_cut missed_cut cut_f1".split()
    df = df[cols]
    df.to_csv(
        out_root / "tessera_structure_scan.tsv",
        sep="\t",
        index=False,
        float_format="%.10g",
    )
    print(f"ALL_FIG3_AND_SCAN_DONE ({len(df)} rows)", flush=True)


if __name__ == "__main__":
    main()
