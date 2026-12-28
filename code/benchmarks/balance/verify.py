from pathlib import Path
import numpy as np
import pandas as pd


def predictive_r2(xy, Y, p):
    cells = np.minimum(((xy - xy.min(0)) / np.ptp(xy, axis=0) * 4).astype(int), 3)
    block = (cells @ [1, 2]) % 4
    assert len(np.unique(block)) == 4
    error = 0.0
    ref = 0.0
    for f in range(4):
        fit = block != f
        u = Y[fit].mean(0)
        ref += np.linalg.norm(Y[~fit] - u) ** 2
        count = np.bincount(p[fit], minlength=p.max() + 1)
        totals = np.zeros((len(count), Y.shape[1]))
        np.add.at(totals, p[fit], Y[fit])
        means = totals / count.clip(min=1)[:, None]
        means[count == 0] = u
        error += np.linalg.norm(Y[~fit] - means[p[~fit]]) ** 2
    return 1 - error / ref


def audit():
    rows = pd.read_table("external.tsv")
    assert len(rows) == 1080
    n = 0
    for sample, g in rows.groupby("sample"):
        with np.load(Path("scc") / (sample + ".npz")) as f:
            xy, M, H = f["xy"], f["marker"], f["image"]
            assert len(f["genes"]) == M.shape[1] == 16
        with np.load(Path("external") / sample / "partitions.npz") as q:
            assert len(q.files) == len(g) == 90
            for row in g.itertuples():
                p = q[f"{row.seed}_{row.method}_{row.head}"]
                assert len(np.unique(p)) == row.k and len(p) == len(xy)
                np.testing.assert_allclose(
                    [row.marker, row.image],
                    [predictive_r2(xy, M, p), predictive_r2(xy, H, p)],
                    atol=1e-8,
                )
                n += 1
    print("Independently reproduced", n, "partitions and", 2 * n, "outcomes")


if __name__ == "__main__":
    audit()
