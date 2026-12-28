from pathlib import Path
import ctypes
import subprocess
import tempfile
import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import NearestNeighbors
import igraph as ig
import leidenalg
from realm import realm
import realm._core as rc


def _knn_overlap(Z1: np.ndarray, Z2: np.ndarray, k: int = 15) -> float:
    i1 = (
        NearestNeighbors(n_neighbors=k + 1)
        .fit(Z1)
        .kneighbors(return_distance=False)[:, 1:]
    )
    i2 = (
        NearestNeighbors(n_neighbors=k + 1)
        .fit(Z2)
        .kneighbors(return_distance=False)[:, 1:]
    )
    return float(np.mean([len(set(a).intersection(b)) / k for a, b in zip(i1, i2)]))


def _leiden_labels(
    Z: np.ndarray, k: int = 15, res: float = 0.6, seed: int = 11
) -> np.ndarray:
    _, idx = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)
    edges = list(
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


def run_two_layer_parity(out_tsv: Path) -> pd.DataFrame:
    base = Path(__file__).resolve().parents[3]
    src = [base.parent / "py-realm/realm/csrc", base.parent / "realm/src"]
    if all(s.is_dir() for s in src):
        for hdr in ("realm_core.cpp", "realm_kernels.h"):
            assert len({(s / hdr).read_bytes() for s in src}) == 1, hdr

    seeds = [11, 19, 29, 41, 53]
    rows = []
    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        for seed in seeds:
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
            np.savetxt(td / f"X_{seed}.tsv", x, delimiter="\t")
            np.savetxt(td / f"xy_{seed}.tsv", xy, delimiter="\t")

        p_ref = realm(
            np.loadtxt(td / "X_11.tsv"),
            coords=np.loadtxt(td / "xy_11.tsv"),
            d=12,
            omega=0.6,
            lam=3.5,
            k_spat=6,
            k_expr=15,
            seed=11,
            cores=1,
            check_connectivity=True,
            return_graphs=True,
        )
        Ae_coo = p_ref.expression_affinity.tocoo()
        As_coo = p_ref.spatial_affinity.tocoo()
        np.savetxt(
            td / "Ae_coo.tsv",
            np.column_stack([Ae_coo.row, Ae_coo.col, Ae_coo.data]),
            delimiter="\t",
        )
        np.savetxt(
            td / "As_coo.tsv",
            np.column_stack([As_coo.row, As_coo.col, As_coo.data]),
            delimiter="\t",
        )
        B_rhs = np.random.default_rng(11).normal(size=(300, 12))
        np.savetxt(td / "B_rhs.tsv", B_rhs, delimiter="\t")

        lib = rc._load_core_lib()
        Au_py = (p_ref.expression_affinity * 0.4 + p_ref.spatial_affinity * 0.6).tocsr()
        Au_py.sort_indices()
        Z_py_l1 = np.zeros((300, 12), dtype=np.float64)
        mres = ctypes.c_double(0.0)
        tits = ctypes.c_int32(0)
        ip = np.ascontiguousarray(Au_py.indptr, dtype=np.int64)
        ix = np.ascontiguousarray(Au_py.indices, dtype=np.int64)
        wu = np.ascontiguousarray(Au_py.data, dtype=np.float64)
        B_c = np.ascontiguousarray(B_rhs, dtype=np.float64)
        lib.realm_block_pcg_csr(
            300,
            12,
            rc._ptr_i64(ip),
            rc._ptr_i64(ix),
            rc._ptr_f64(wu),
            0.0,
            3.5,
            rc._ptr_f64(B_c),
            rc._ptr_f64(Z_py_l1),
            1e-10,
            500,
            ctypes.byref(mres),
            ctypes.byref(tits),
        )

        subprocess.run(
            ["Rscript", "--vanilla", str(Path(__file__).with_suffix(".R")), str(td)],
            check=True,
        )

        Z_r_l1 = np.loadtxt(td / "r_l1_pcg.tsv")
        l1_rel = float(np.linalg.norm(Z_r_l1 - Z_py_l1) / np.linalg.norm(Z_py_l1))
        l1_max = float(np.max(np.abs(Z_r_l1 - Z_py_l1)))
        assert l1_rel < 1e-12, f"Layer 1 fixed-graph solver mismatch: rel_err={l1_rel}"
        rows.append(
            dict(
                layer="layer1_fixed_graph_pcg",
                mode="explicit",
                seed=11,
                spatial=1,
                spearman=1.0,
                procrustes_rel=l1_rel,
                max_abs=l1_max,
                knn15_overlap=1.0,
                leiden_ari=1.0,
                leiden_nmi=1.0,
                delta_omega=0.0,
                delta_lam=0.0,
                r_energy=np.nan,
                py_energy=np.nan,
            )
        )

        for mode in ("explicit", "auto"):
            for sp in (0, 1):
                for seed in seeds:
                    x = np.loadtxt(td / f"X_{seed}.tsv")
                    xy = np.loadtxt(td / f"xy_{seed}.tsv") if sp else None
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
                    zr = np.loadtxt(td / f"r_{mode}_{seed}_{sp}.tsv")
                    rmeta = [
                        float(v)
                        for v in (td / f"rmeta_{mode}_{seed}_{sp}.txt")
                        .read_text()
                        .strip()
                        .split("\t")
                    ]
                    zp = p.embedding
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
                    if mode == "explicit":
                        assert rel < 1e-4, (
                            f"Layer 2a explicit mismatch seed={seed} sp={sp}: rel={rel}"
                        )
                        assert knn >= 0.99, (
                            f"Layer 2a kNN overlap low seed={seed} sp={sp}: knn={knn}"
                        )
                        assert ari >= 0.99, (
                            f"Layer 2a Leiden ARI low seed={seed} sp={sp}: ari={ari}"
                        )
                    rows.append(
                        dict(
                            layer="layer2_explicit"
                            if mode == "explicit"
                            else "layer2_auto",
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
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_tsv, sep="\t", index=False)
    print(
        df.groupby(["layer", "spatial"])[
            ["spearman", "procrustes_rel", "knn15_overlap", "leiden_ari", "delta_lam"]
        ]
        .agg(["min", "max"])
        .to_string()
    )
    return df


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[3]
    run_two_layer_parity(base / "results/final_validation/parity_two_layer.tsv")
