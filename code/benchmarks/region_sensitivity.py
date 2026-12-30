import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def evaluate(xy, y, arrays):
    tree = cKDTree(xy)
    g = tree.sparse_distance_matrix(
        tree, 1.35 * np.median(tree.query(xy, 2)[0][:, 1]), output_type="coo_matrix"
    )

    def comp(v):
        mask = v[g.row] == v[g.col]
        return connected_components(
            coo_matrix(
                (np.ones(mask.sum()), (g.row[mask], g.col[mask])), shape=g.shape
            ),
            directed=False,
        )[1]

    t = comp(y)
    islands = [
        np.flatnonzero(t == i)
        for i, n in enumerate(np.bincount(t))
        if 5 <= n <= len(y) * 0.05
    ]

    def overlap(idx, p, sizes):
        v, n = np.unique(p[idx], return_counts=True)
        return np.max(n / (sizes[v] + len(idx) - n))

    null = comp(np.zeros(len(y)))
    sizes = np.bincount(null)
    base = [overlap(i, null, sizes) for i in islands]
    for (m, res), pred in arrays.items():
        p = comp(pred)
        ps = np.bincount(p)
        _, raw = np.unique(pred, return_inverse=True)
        rs = np.bincount(raw)

        def avg(seq):
            return np.mean(seq) if seq else np.nan

        ious = [overlap(i, p, ps) for i in islands]
        yield dict(
            method=m,
            res=res,
            n_regions=len(islands),
            isolated=base.count(1),
            null_iou=avg(base),
            component=avg(ious),
            attached=avg([v for v, b in zip(ious, base) if b < 1]),
            cluster=avg([overlap(i, raw, rs) for i in islands]),
        )


def main(root, out):
    scan = pd.read_table(root / "stable/final/structure_scan.tsv")
    rows = []
    for (s, seed), df in scan.groupby(["sample", "seed"]):
        name = f"{s}__{seed}"
        with np.load(root / "emb/internal" / (name + ".npz")) as z:
            xy, y = z["xy"], z["y"]
        arrays = {}
        for f in [
            root / f"stable/readout/internal/{name}/labels.npz",
            root / f"stable/verify/extra_labels/internal/{name}.npz",
        ]:
            with np.load(f) as z:
                for k in z.files:
                    if "__scan_" in k:
                        m, r = k.split("__scan_")
                        arrays[m, float(r)] = z[k]
                if "REALM__auto_leiden" in z:
                    for m in ["REALM", "Initial", "Init_dual"]:
                        arrays[m, -1.0] = z[m + "__auto_leiden"]
        if len(arrays) != 39:
            raise ValueError((s, seed, len(arrays)))
        for row in evaluate(xy, y, arrays):
            rows.append(dict(sample=s, donor=df.donor.iloc[0], seed=seed, **row))
    d = pd.DataFrame(rows)
    key = ["sample", "seed", "method", "res"]
    t = d.merge(scan, on=key, validate="one_to_one")
    if len(t) != 2880:
        raise ValueError(len(t))
    np.testing.assert_allclose(t.component, t.island_iou, atol=1e-12, rtol=0)
    d.to_csv(out, sep="\t", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    main(**vars(p.parse_args()))
