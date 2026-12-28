from pathlib import Path
import numpy as np
import pandas as pd
from benchmark import root, original, ad, inputs, heads, save
from scipy.optimize import linear_sum_assignment
from score import table


def align(y, p):
    t = table(y, np.unique(p, return_inverse=True)[1])
    a, b = linear_sum_assignment(-t.T)
    q = np.unique(p, return_inverse=True)[1]
    new = np.full(len(q), -1)
    for k, m in zip(a, b):
        new[q == k] = m
    return new


def write(name, xy, y, ps):
    names, t = np.unique(y, return_inverse=True)
    df = pd.DataFrame(dict(x=xy[:, 0], y=xy[:, 1], reference=t, name=y))
    for method, p in ps.items():
        df[method] = align(t, p)
        df["raw_" + method] = p
    save(df, root / f"out/map_{name}.tsv")


for p, donor, h in inputs():
    if p.stem not in ("her2st_A1", "maynard_dlpfc_151669"):
        continue
    a = ad.read_h5ad(p)
    pred = {}
    for sub, methods in [
        ("predictions", ["Initial", "REALM"]),
        ("refs", ["GraphPCA", "BANKSY_0.8"]),
    ]:
        with np.load(root / sub / p.stem / "pred_11.npz") as f:
            for m in methods:
                pred[m] = f[m + "_" + heads[0]]
    write(p.stem, np.asarray(a.obsm["spatial"]), a.obs.domain.astype(str).values, pred)

if (root / "out/crc.tsv").exists():
    df = pd.read_table(root / "out/crc.tsv")
    name = df.groupby("sample").n.mean().idxmax()
    with np.load(root / "external" / (name + ".npz")) as f:
        xy, y = f["xy"], f["y"]
    with np.load(root / "external" / name / "pred_11.npz") as f:
        pred = {
            m: f[m + "_" + heads[0]]
            for m in ["Initial", "REALM", "GraphPCA", "BANKSY_0.8"]
        }
    write(name, xy, y, pred)
