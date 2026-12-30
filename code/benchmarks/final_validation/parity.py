from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import NearestNeighbors
import igraph as ig
import leidenalg
from realm import build_local_affinity_graph, realm


def _knn_overlap(Z1: np.ndarray, Z2: np.ndarray, k: int = 15) -> float:
    i1 = NearestNeighbors(n_neighbors=k).fit(Z1).kneighbors(return_distance=False)
    i2 = NearestNeighbors(n_neighbors=k).fit(Z2).kneighbors(return_distance=False)
    return float(np.mean([len(set(a).intersection(b)) / k for a, b in zip(i1, i2)]))


def _leiden_labels(
    Z: np.ndarray, k: int = 15, res: float = 0.6, seed: int = 11
) -> np.ndarray:
    _, idx = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)
    edges = sorted(
        {(min(i, int(j)), max(i, int(j))) for i in range(len(Z)) for j in idx[i, 1:]}
    )
    g = ig.Graph(n=len(Z), edges=edges, directed=False)
    part = leidenalg.find_partition(
        g,
        leidenalg.RBConfigurationVertexPartition,
        resolution_parameter=res,
        seed=seed,
    )
    return np.asarray(part.membership, dtype=int)


SEEDS = (11, 19, 29, 41, 53)


def read_matrix(path):
    return np.fromfile(path, dtype="<f8").reshape(-1, 300).T


def prepare(td):
    td.mkdir(parents=True, exist_ok=False)
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        xy = rng.normal(size=(300, 2))
        x = np.log1p(
            rng.poisson(
                np.exp(
                    rng.normal(size=(300, 70)) * 0.6
                    + np.eye(3)[
                        (xy[:, 0] > 0.2).astype(int) + (xy[:, 1] > 0.2).astype(int)
                    ]
                    @ rng.normal(size=(3, 70))
                    * 0.45
                )
            )
        )
        x.T.astype("<f8").tofile(td / f"X_{seed}.bin")
        xy.T.astype("<f8").tofile(td / f"xy_{seed}.bin")


def compare(td):
    base = Path(__file__).resolve().parents[3]
    src = [base.parent / "py-realm/realm/csrc", base.parent / "realm/src"]
    if all(folder.is_dir() for folder in src):
        for header in (
            "realm_core.cpp",
            "realm_kernels.h",
            "realm_fit.h",
            "realm_api.h",
        ):
            if (src[0] / header).read_bytes() != (src[1] / header).read_bytes():
                raise ValueError(f"Native sources differ in {header}")
    graph = build_local_affinity_graph(read_matrix(td / "X_11.bin"), cores=1)
    ref = read_matrix(td / "r_graph.bin")
    graph_error = float(np.max(np.abs(graph.toarray() - ref)))
    if graph_error != 0:
        raise ValueError(f"Affinity graph mismatch: {graph_error}")
    rows = []
    for mode in ("explicit", "auto"):
        for sp in (0, 1):
            for seed in SEEDS:
                x = read_matrix(td / f"X_{seed}.bin")
                xy = read_matrix(td / f"xy_{seed}.bin") if sp else None
                if mode == "explicit":
                    p = realm(
                        x,
                        coords=xy,
                        d=12,
                        omega=0.6 * sp,
                        lam=3.5,
                        k_spat=6,
                        k_expr=15,
                        seed=seed,
                        cores=1,
                        check_connectivity=True,
                    )
                else:
                    p = realm(
                        x,
                        coords=xy,
                        d=12,
                        omega="auto" if sp else 0.0,
                        lam="auto",
                        seed=seed,
                        cores=1,
                        check_connectivity=True,
                    )
                assert (
                    p.energy_monotone
                    and p.n_components_final == p.n_components_init
                    and p.cg_converged
                )
                zr = read_matrix(td / f"r_{mode}_{seed}_{sp}.bin")
                rmeta = [
                    float(v)
                    for v in (td / f"rmeta_{mode}_{seed}_{sp}.txt")
                    .read_text()
                    .strip()
                    .split("\t")
                ]
                zp = p.embedding
                if zr.tobytes() != zp.tobytes():
                    raise ValueError(f"Embedding mismatch for {mode}, {seed}, {sp}")
                if [
                    p.omega_eff,
                    p.lam_eff,
                    p.energy_final,
                    p.trajectory[-1]["max_cg_rel_residual"],
                    p.k_macro,
                ] != rmeta:
                    raise ValueError(f"Diagnostics mismatch for {mode}, {seed}, {sp}")
                if (
                    rmeta[3] > 1e-5
                    or np.max(np.abs(p.gene_basis.T @ p.gene_basis - np.eye(12)))
                    >= 1e-8
                ):
                    raise ValueError(
                        "Solver residual or basis orthogonality out of bounds"
                    )
                R, _ = orthogonal_procrustes(zr, zp)
                rel = float(np.linalg.norm(zr @ R - zp) / np.linalg.norm(zp))
                rho = float(spearmanr(pdist(zp), pdist(zr)).statistic)
                knn = _knn_overlap(zp, zr, k=15)
                lp, lr = (
                    _leiden_labels(zp, seed=seed),
                    _leiden_labels(zr, seed=seed),
                )
                ari = float(adjusted_rand_score(lp, lr))
                nmi = float(normalized_mutual_info_score(lp, lr))
                if rel >= 1e-4 or knn < 0.99 or ari < 0.99:
                    raise ValueError(f"Partition mismatch for {mode}, {seed}, {sp}")
                rows.append(
                    dict(
                        graph_max_abs=graph_error,
                        mode=mode,
                        seed=seed,
                        spatial=sp,
                        spearman=rho,
                        procrustes_rel=rel,
                        max_abs=float(np.max(np.abs(zr @ R - zp))),
                        knn15_overlap=knn,
                        leiden_ari=ari,
                        leiden_nmi=nmi,
                        delta_omega=abs(float(p.omega_eff) - rmeta[0]),
                        delta_lam=abs(float(p.lam_eff) - rmeta[1]),
                        r_energy=rmeta[2],
                        py_energy=float(p.energy_final),
                    )
                )

    df = pd.DataFrame(rows)
    df.to_csv(td / "public_parity.tsv", sep="\t", index=False, mode="x")
    print(
        df.groupby(["mode", "spatial"])[
            ["spearman", "procrustes_rel", "knn15_overlap", "leiden_ari", "delta_lam"]
        ]
        .agg(["min", "max"])
        .to_string()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "compare"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.directory)
    else:
        compare(args.directory)
