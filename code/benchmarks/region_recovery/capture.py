from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
import sys
import numpy as np
import anndata as ad
from scipy import sparse
from observed import run_realm_cpp, _load_realm_cpp_lib

root = Path(__file__).resolve().parent
cache = root / "cache"
seeds = (11, 19, 29, 41, 53)


def inputs():
    data_root = Path(
        os.environ.get(
            "REALM_DATA_ROOT", str(Path(__file__).resolve().parents[3] / "data")
        )
    )
    manifest_dir = (
        root
        if (root / "primary_manifest.tsv").is_file()
        else (Path(__file__).resolve().parents[3] / "data/manifests")
    )
    files = []
    for name in ("primary_manifest.tsv", "tier2_ext_her2st_manifest.tsv"):
        for row in csv.DictReader((manifest_dir / name).open(), delimiter="\t"):
            p = Path(row["path"])
            if not p.is_absolute():
                p = data_root / p
            if p.stem.startswith(("hbrc1_", "maynard_", "her2st_")):
                files.append((p, row["donor_id"], ""))
    if len(set(p.stem for p, _, _ in files)) != 21:
        raise ValueError(files)
    return sorted(files, key=lambda x: (not x[0].stem.startswith("her2st_"), x[0].stem))


def edge_stats(A, y):
    i, j = A.nonzero()
    w = A.data
    d = A.sum(axis=1).A1
    eff = d**2 / A.multiply(A).sum(axis=1).A1
    return np.array(
        [np.mean(eff), np.quantile(eff, 0.1), w[y[i] != y[j]].sum() / w.sum()]
    )


def capture(job):
    p, donor, _ = job
    data = ad.read_h5ad(p)
    X = data.X[:, np.asarray(data.var["highly_variable"], bool)]
    X = np.asarray(X.toarray() if sparse.issparse(X) else X, dtype=np.float64)
    coords = np.asarray(data.obsm["spatial"], dtype=float)
    _, y = np.unique(data.obs["domain"].astype(str).values, return_inverse=True)
    for seed in seeds:
        dest = cache / f"{p.stem}_{seed}.npz"
        if dest.exists():
            continue
        res = run_realm_cpp(X, coords, seed=seed, n_jobs=4, return_edge_history=True)
        z = np.stack(res["Z_history"])
        if not (
            np.array_equal(z[-1], res["Z"])
            and res["cg_converged"]
            and res["energy_monotone"]
        ):
            raise ValueError((p, seed))
        es = np.array(
            [
                [edge_stats(a, y), edge_stats(b, y)]
                for a, b in zip(res["A_e_history"], res["A_s_history"])
            ]
        )
        temp = dest.with_suffix(".tmp.npz")
        np.savez(
            temp,
            z=z,
            coords=coords,
            y=y,
            seed=seed,
            donor=donor,
            sample=p.stem,
            stats=es,
            trajectory=json.dumps(res["trajectory"]),
        )
        temp.replace(dest)
        print(p.stem, seed, z.shape, flush=True)
    return p.stem


if __name__ == "__main__":
    cache.mkdir(exist_ok=True)
    _load_realm_cpp_lib()
    with ProcessPoolExecutor(max_workers=3) as pool:
        print(list(pool.map(capture, inputs())))
