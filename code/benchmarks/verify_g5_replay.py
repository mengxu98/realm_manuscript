import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from umap.umap_ import smooth_knn_dist

from g5_protocol import (
    HEADS,
    SCAN_GRID,
    G5_VERSION,
    bandwidths,
    neighbors,
    fuzzy_from_neighbors,
    partition,
)
from graph_readout.run_gpu import score_partition
from replay_g5 import digest, GPU
from run_unified_g5 import _spatial_adj, _partition_metrics


def check_one(spec):
    emb, root, group, name, strict, out = spec
    work = root / group / name
    path = emb / ("internal" if group in GPU else group) / (name + ".npz")
    scores = pd.read_table(work / "scores.tsv")
    checks, extra, new_labels = [], [], {}
    with np.load(path) as data, np.load(work / "labels.npz") as labels:
        y = data["y"]
        for method, part in scores.groupby("method"):
            if group in GPU:
                with np.load(emb / method / path.name) as fp:
                    z = fp["embedding"]
            else:
                z = data[method]
            if (
                len(part) != 4
                or set(part.protocol) != set(HEADS)
                or set(part.embedding_hash) != {sha256(z.tobytes()).hexdigest()}
            ):
                raise ValueError((work, method))
            if set(part.input_hash) != {data["input_hash"].item()}:
                raise ValueError((work, method, "source"))
            expected = part.iloc[0]
            max_diff = 0.0
            for row in part.itertuples():
                pred = labels[method + "__" + row.protocol]
                m = score_partition(y, pred)
                if len(pred) != len(y) or m["n_clusters"] != row.n_clusters:
                    raise ValueError((work, method, row.protocol, "label count"))
                if row.protocol == "exact_leiden" and row.n_clusters != min(
                    len(z), len(np.unique(y))
                ):
                    raise ValueError((work, method, "target"))
                errs = [
                    abs(m[key] - getattr(row, key)) for key in ("macro", "ari", "nmi")
                ]
                if not np.isfinite(errs).all() or max(errs) > 1e-12:
                    raise ValueError((work, method, row.protocol, errs))
                max_diff = max(max_diff, max(errs))
            check = dict(
                arm=root.name,
                group=group,
                sample=expected["sample"],
                seed=expected.seed,
                method=method,
                labels=len(part),
                max_error=max_diff,
                nodes=len(z),
            )
            if strict:
                seed = int(expected.seed)
                d, idx = neighbors(z)
                g = fuzzy_from_neighbors(z, d, idx)
                if set(part.graph_hash) != {digest(g)}:
                    raise ValueError((work, method, "graph mismatch"))
                sigma, rho = bandwidths(d)
                ref = getattr(smooth_knn_dist, "py_func", smooth_knn_dist)
                if name == "her2st_H1__11" or len(z) < 20:
                    np.testing.assert_allclose(
                        (sigma, rho),
                        ref(d.astype(np.float32), float(d.shape[1] - 1)),
                        rtol=1e-5,
                        atol=1e-6,
                    )
                if group != "ablations":
                    raw, _ = (
                        NearestNeighbors(n_neighbors=d.shape[1], metric="euclidean")
                        .fit(np.asarray(z, dtype=float))
                        .kneighbors(np.asarray(z, dtype=float))
                    )
                    legacy, _ = smooth_knn_dist(
                        raw.astype(np.float32),
                        float(d.shape[1] - 1),
                        local_connectivity=1.0,
                    )
                    zeroed, _ = smooth_knn_dist(
                        d.astype(np.float32),
                        float(d.shape[1] - 1),
                        local_connectivity=1.0,
                    )
                    check.update(
                        raw_nonzero_self=int(np.sum(raw[:, 0] != 0)),
                        raw_bad=int(np.sum(~np.isfinite(legacy))),
                        zeroed_bad=int(np.sum(~np.isfinite(zeroed))),
                        strict_bad=int(np.sum(~np.isfinite(sigma))),
                        strict_edges=g.ecount(),
                        unit_edges=int(np.sum(np.asarray(g.es["weight"]) == 1.0)),
                    )
                if expected.cohort in {"DLPFC_noncal", "HER2st"} and (
                    group in GPU or method == "Init_dual"
                ):
                    adj = _spatial_adj(data["xy"])
                    auto = part[part.protocol == "auto_leiden"].iloc[0]
                    for res in SCAN_GRID:
                        pred = partition(g, res, seed)
                        new_labels[f"{method}__scan_{res}"] = pred
                        if res == auto.res:
                            np.testing.assert_array_equal(
                                pred, labels[method + "__auto_leiden"]
                            )
                        extra.append(
                            dict(
                                sample=auto["sample"],
                                cohort=auto.cohort,
                                donor=auto.donor,
                                seed=seed,
                                method=method,
                                input_hash=auto.input_hash,
                                res=res,
                                **_partition_metrics(y, pred, adj),
                            )
                        )
            checks.append(check)
    if new_labels:
        dest = out / "extra_labels" / group
        dest.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dest / path.name, **new_labels)
    return checks, extra


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--emb", type=Path, required=True)
    p.add_argument("--readout", type=Path, required=True)
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--manual", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    scope = p.add_mutually_exclusive_group()
    scope.add_argument("--gpu-only", action="store_true")
    scope.add_argument("--extra-ablations", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sets = sorted(p.stem for p in (a.emb / "internal").glob("*__*.npz"))
    if len(sets) != 130:
        raise ValueError("Incomplete embedding files")
    jobs = []
    for path, expected in [
        (a.readout, G5_VERSION),
        (a.previous, "previous"),
        (a.manual, "manual"),
    ]:
        if (path / "protocol.txt").read_text().strip() != expected:
            raise ValueError(path)
        groups = ["internal"]
        if path != a.manual:
            groups += ["external", *GPU]
        if path == a.readout:
            groups.append("ablations")
        if a.extra_ablations:
            groups = ["ablations"] if path != a.readout else []
        for group in groups:
            if (group in GPU) == a.gpu_only:
                jobs.extend(
                    (a.emb, path, group, s, path == a.readout, a.out) for s in sets
                )
    mode = "ablations" if a.extra_ablations else "gpu" if a.gpu_only else "cpu"
    checks, extra = [], []
    with ProcessPoolExecutor(a.workers) as pool:
        for i, (r, s) in enumerate(pool.map(check_one, jobs)):
            checks.extend(r)
            extra.extend(s)
            if i % 100 == 0:
                print(i, len(jobs), flush=True)
    frame = pd.DataFrame(checks)
    add = pd.DataFrame(extra)
    expected = {"ablations": (0, 9800), "gpu": (2880, 3120), "cpu": (960, 17380)}
    if (len(add), frame.labels.sum()) != expected[mode]:
        raise ValueError((len(add), frame.labels.sum()))
    frame.to_csv(a.out / ("verification_" + mode + ".tsv"), sep="\t", index=False)
    if len(add):
        add.to_csv(a.out / ("extra_scan_" + mode + ".tsv"), sep="\t", index=False)
    print(
        mode,
        len(frame),
        frame.labels.sum(),
        len(add),
        frame.max_error.max(),
        flush=True,
    )


if __name__ == "__main__":
    main()
