import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import realm
from check_environment import require_frozen_realm
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA

from g5_protocol import G5_VERSION, fuzzy_graph, predict
from region_recovery.reference import Run_GPCA

SEEDS = (11, 19, 29, 41, 53)
TARGETS = (6, 9, 12)


def heldout(xy, h, p):
    a = np.clip(
        ((xy - xy.min(0)) / np.maximum(np.ptp(xy, axis=0), 1e-9) * 4).astype(int), 0, 3
    )
    folds = (a[:, 0] + 2 * a[:, 1]) % 4
    num = den = 0.0
    for k in range(4):
        test = folds == k
        train = ~test
        mu = h[train].mean(0)
        pred = np.repeat(mu[None, :], test.sum(), axis=0)
        for t in np.unique(p[test]):
            b = train & (p == t)
            if b.any():
                pred[p[test] == t] = h[b].mean(0)
        num += np.sum((h[test] - pred) ** 2)
        den += np.sum((h[test] - mu) ** 2)
    return 1 - num / den


def run(spec):
    root, out, sample, donor = spec
    with np.load(root / "scc" / f"{sample}.npz") as data:
        x, xy, h, img = [np.asarray(data[k], float) for k in ("x", "xy", "marker", "image")]
    tree = cKDTree(xy)
    step = np.median(tree.query(xy, k=2)[0][:, 1])
    i, j = tree.query_pairs(1.35 * step, output_type="ndarray").T
    gp, _ = Run_GPCA(
        ad.AnnData(x - x.mean(0)), location=xy, platform="ST",
        n_components=20, mode="exact", _lambda=0.5,
    )
    rows = []
    for seed in SEEDS:
        embs = dict(GraphPCA=np.asarray(gp), PCA=PCA(n_components=20, random_state=seed).fit_transform(x))
        for m, kw in (("REALM", {}), ("Initial", dict(max_iters=1, dual_readout="none"))):
            embs[m] = realm.realm(
                x, coords=xy, seed=seed, d=20, cores=2, check_connectivity=True, **kw
            ).embedding
        for lam in (0.2, 0.8):
            bank = root / "external" / sample / f"bank{lam}_{seed}.bin"
            embs[f"BANKSY_{lam}"] = np.fromfile(bank).reshape(len(x), 20)
        arrays = dict(xy=xy, marker=h, image=img)
        for method, z in embs.items():
            graph = fuzzy_graph(z, seed=seed)
            for protocol, head, targets in (
                ("auto_leiden", "auto_leiden", (0,)),
                ("matched_leiden", "exact_leiden", TARGETS),
                ("matched_kmeans", "kmeans_oracle_k", TARGETS),
            ):
                for target in targets:
                    p = predict(z, graph, head, seed, target)[0].astype("<i4")
                    k = len(np.unique(p))
                    if target and k != target:
                        raise ValueError((method, target, k))
                    arrays[f"{method}__{protocol}__{target}"] = p
                    rows.append(dict(
                        sample=sample, donor=donor, seed=seed, method=method,
                        protocol=protocol, k=k, ref_k=target, n=len(x),
                        marker_r2=heldout(xy, h, p), image_r2=heldout(xy, img, p),
                        cut_rate=np.mean(p[i] != p[j]),
                        labels_sha256=sha256(p.tobytes()).hexdigest(),
                    ))
        np.savez_compressed(out / f"{sample}__{seed}.npz", **arrays)
    print(sample, len(rows), flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if G5_VERSION != "g5-strict":
        raise ValueError("Expected the strict downstream protocol")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    require_frozen_realm()
    args.out.mkdir(parents=True, exist_ok=False)
    prep = pd.read_table(args.root / "prepare.tsv")
    if len(prep) != 12 or prep.donor.nunique() != 4 or realm.__version__ != "0.5.0":
        raise ValueError("Unexpected cohort or software version")
    specs = [(args.root, args.out, r.sample, r.donor) for r in prep.itertuples()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        result = pd.concat(pool.map(run, specs), ignore_index=True)
    if len(result) != 2520 or result.isna().any().any():
        raise ValueError("Incomplete cSCC comparison")
    result.to_csv(args.out / "cscc_grid.tsv", sep="\t", index=False)
