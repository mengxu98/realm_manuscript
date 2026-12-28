import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
from benchmark import root, heads, save, cluster_embedding
from extension import classes
from experimental import run_realm_cpp

matrix = root / "crc/matrix.h5"
annotation = root / "crc/annotation.csv"
with h5py.File(matrix) as f:
    m = f["matrix"]
    bar = m["barcodes"][:].astype(str)
    X = sparse.csr_matrix(
        (m["data"][:].astype(float), m["indices"][:], m["indptr"][:]),
        shape=tuple(m["shape"][:][::-1]),
    )
    assert np.all(m["features/feature_type"][:].astype(str) == "Gene Expression")
xy = np.array([[int(b.split("_")[2]), int(b.split("_")[3].split("-")[0])] for b in bar])
X = (sparse.diags(1e4 / np.maximum(1, X.sum(1).A1)) @ X).tocsr()
X.data = np.log1p(X.data)
var = X.multiply(X).mean(0).A1 - X.mean(0).A1 ** 2
x = X[:, np.argsort(-var, kind="stable")[:2000]].toarray()
del X
for path in sorted((root / "external").glob("crc_*.npz")):
    a, b = map(int, path.stem.split("_")[1:])
    mask = ((xy // 72) == [a, b]).all(1)
    with np.load(path) as f:
        np.testing.assert_array_equal(x[mask], f["x"])
y = pd.read_csv(annotation, index_col=0, header=None, sep="\t")[1].reindex(bar)
assert not y.isna().any()
ok = (y != "Outside").values
names, t = np.unique(y[ok].values, return_inverse=True)
assert len(names) == 6 and ok.sum() == 137048
print("input", x.shape, names, flush=True)
z = run_realm_cpp(
    x, xy.astype(float), seed=11, n_jobs=8, audit=True, check_connectivity=True
)
assert (
    z["energy_monotone"]
    and z["cg_converged"]
    and z["n_components_init"] == z["n_components_final"]
)
print("embedded", z["wall_seconds"], flush=True)
maps = dict(
    xy=xy[ok].astype(np.int16), label=t.astype(np.int8), names=names.astype(str)
)
scores = []
details = []
for method, q in [
    ("Initial", z["inspection"]["Z0"]),
    ("REALM", z["Z"]),
    (
        "PCA",
        PCA(n_components=20, svd_solver="randomized", random_state=11).fit_transform(x),
    ),
]:
    p, meta = cluster_embedding(q, mode=heads[0], seed=11)
    p = np.unique(p[ok], return_inverse=True)[1]
    num = p.max() + 1
    counts = np.bincount(t * num + p, minlength=len(names) * num).reshape(-1, num)
    i, j = linear_sum_assignment(-counts.T)
    f = np.zeros(len(names))
    f[j] = 2 * counts[j, i] / (counts.sum(1)[j] + counts.sum(0)[i])
    maps[method] = p.astype(np.int16)
    lab = np.full(len(p), -1, dtype=np.int16)
    for g, h in zip(i, j):
        lab[p == g] = h
    maps[method + "_aligned"] = lab
    for k, name in enumerate(names):
        details.append(
            dict(
                method=method,
                label=name,
                bins=counts.sum(1)[k],
                f1=f[k],
                retention=counts[k].max() / counts[k].sum(),
            )
        )
    scores.append(
        dict(
            method=method,
            n=len(t),
            resolution=meta["selected_resolution"],
            small=f[counts.sum(1) <= 0.12 * len(t)].mean(),
            **classes(t, p),
        )
    )
    print(scores[-1], flush=True)
np.savez_compressed(root / "out/colon_map.npz", **maps)
save(pd.DataFrame(scores), root / "out/colon_whole.tsv")
save(pd.DataFrame(details), root / "out/colon_classes.tsv")
