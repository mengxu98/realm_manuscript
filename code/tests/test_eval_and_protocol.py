from pathlib import Path
import numpy as np
from scipy import sparse
import yaml

from eval.clustering_heads import cluster_embedding
from eval.metrics import (
    compute_boundary_f1,
    compute_classification_metrics,
    compute_frozen_graph_cross_boundary_ap,
    compute_mcr2_delta_r,
    donor_paired_bootstrap,
    evaluate_prediction_bundle,
)
from sparse_graph import (
    build_symmetric_knn_affinity,
    normalized_commutator_probe,
    normalized_laplacian,
    solve_graph_filtered_basis,
)


def _grid_adj(rows: int, cols: int) -> sparse.csr_matrix:
    n = rows * cols
    r_idx = []
    c_idx = []
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    r_idx.append(u)
                    c_idx.append(nr * cols + nc)
    return sparse.csr_matrix((np.ones(len(r_idx)), (r_idx, c_idx)), shape=(n, n))


def test_protocol_donor_splits_are_disjoint() -> None:
    cfg_path = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "configs"
        / "benchmark_protocol.yaml"
    )
    cfg = yaml.safe_load(cfg_path.read_text())
    tier_donors = {}
    for tier_name, groups in cfg["tiers"].items():
        donors = set()
        for entries in groups.values():
            for item in entries:
                donors.update(item["donors"])
        tier_donors[tier_name] = donors
    names = list(tier_donors.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = tier_donors[names[i]].intersection(tier_donors[names[j]])
            assert len(overlap) == 0, (
                f"Donor overlap between {names[i]} and {names[j]}: {overlap}"
            )


def test_single_cluster_and_imbalanced_guards() -> None:
    y_true = np.array(["A"] * 90 + ["B"] * 5 + ["C"] * 5)
    y_single = np.zeros(100, dtype=np.int64)
    res = compute_classification_metrics(y_true, y_single, thin_fraction_threshold=0.12)
    assert res["single_cluster_warning"] is True
    assert res["n_pred_clusters"] == 1
    assert res["thin_domain_mean_f1"] == 0.0
    assert abs(res["ari"]) < 1e-9

    adj = _grid_adj(10, 10)
    b0 = compute_boundary_f1(y_true, y_single, adj, hop_tolerance=0)
    assert b0["f1"] == 0.0
    assert b0["n_pred_boundary"] == 0.0


def test_boundary_f1_hop_tolerance() -> None:
    adj = _grid_adj(6, 6)
    y_true = np.array([0 if (i % 6) < 3 else 1 for i in range(36)])
    y_shifted = np.array([0 if (i % 6) < 2 else 1 for i in range(36)])
    b0 = compute_boundary_f1(y_true, y_shifted, adj, hop_tolerance=0)
    b1 = compute_boundary_f1(y_true, y_shifted, adj, hop_tolerance=1)
    assert b0["f1"] < b1["f1"]
    assert b1["f1"] > 0.99


def test_frozen_graph_cross_boundary_ap_and_null() -> None:
    adj = _grid_adj(8, 8)
    y_true = np.array([0 if (i % 8) < 4 else 1 for i in range(64)])
    tri = sparse.triu(adj, k=1).tocoo()
    true_scores = (y_true[tri.row] != y_true[tri.col]).astype(np.float64)
    rng = np.random.default_rng(7)
    rand_scores = rng.uniform(0.0, 1.0, size=len(tri.row))
    res_true = compute_frozen_graph_cross_boundary_ap(
        true_scores, tri.row, tri.col, y_true, n_null=50, seed=11
    )
    res_rand = compute_frozen_graph_cross_boundary_ap(
        rand_scores, tri.row, tri.col, y_true, n_null=50, seed=11
    )
    assert res_true["ap_obs"] > 0.99
    assert res_true["ap_delta"] > 0.40
    assert abs(res_rand["ap_delta"]) < 0.15


def test_clustering_heads_no_label_leakage_and_parity() -> None:
    rng = np.random.default_rng(19)
    centers = np.array([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]])
    Z = np.vstack([c + 0.35 * rng.standard_normal((40, 3)) for c in centers])
    y_true = np.repeat([0, 1, 2], 40)
    pred_est, info_est = cluster_embedding(Z, mode="leiden_estimated_k", seed=11)
    pred_ora, info_ora = cluster_embedding(
        Z, mode="gmm_oracle_k", n_clusters=3, seed=11
    )
    assert info_est["head"] == "leiden_estimated_k"
    assert info_ora["head"] == "gmm_oracle_k"
    m_est = evaluate_prediction_bundle(
        y_true, pred_est, Z, ref_adj=None, contiguous_domains=False
    )
    m_ora = evaluate_prediction_bundle(
        y_true, pred_ora, Z, ref_adj=None, contiguous_domains=False
    )
    assert m_est["ari"] > 0.95
    assert m_ora["ari"] > 0.95
    assert m_est["mcr2_delta_r"] > 0.5


def test_mcr2_orthogonal_vs_collapsed() -> None:
    rng = np.random.default_rng(29)
    z_orth = np.vstack(
        [
            np.hstack([np.ones((30, 1)), 0.05 * rng.standard_normal((30, 3))]),
            np.hstack(
                [
                    0.05 * rng.standard_normal((30, 1)),
                    np.ones((30, 1)),
                    0.05 * rng.standard_normal((30, 2)),
                ]
            ),
        ]
    )
    z_col = np.ones((60, 4)) + 0.01 * rng.standard_normal((60, 4))
    y = np.repeat([0, 1], 30)
    r_orth = compute_mcr2_delta_r(z_orth, y, eps2=0.5)["mcr2_delta_r"]
    r_col = compute_mcr2_delta_r(z_col, y, eps2=0.5)["mcr2_delta_r"]
    assert r_orth > r_col + 0.2


def test_donor_equal_bootstrap() -> None:
    vals_a = [0.9, 0.9, 0.9, 0.9, 0.4]
    vals_b = [0.5, 0.5, 0.5, 0.5, 0.6]
    donors = ["D1", "D1", "D1", "D1", "D2"]
    boot = donor_paired_bootstrap(vals_a, vals_b, donors, n_boot=500, seed=11)
    assert boot["n_donors"] == 2
    assert abs(boot["donor_equal_delta"] - 0.1) < 1e-9


def test_sparse_solver_and_commutator_10k_sanity() -> None:
    rng = np.random.default_rng(41)
    n = 10000
    coords = rng.uniform(0.0, 100.0, size=(n, 2))
    X = rng.standard_normal((n, 30))
    A = build_symmetric_knn_affinity(coords, k=6)
    assert A.nnz > 0
    assert np.all(A.data > 0)
    L = normalized_laplacian(A)
    out = solve_graph_filtered_basis(
        X, L, lam=2.0, gamma=0.1, d=12, cg_tol=1e-6, seed=11
    )
    assert out["max_cg_rel_residual"] < 1e-5
    W_g = out["W_g"]
    ortho_err = float(np.linalg.norm(W_g.T @ W_g - np.eye(12)))
    assert ortho_err < 1e-6
    comm = normalized_commutator_probe(
        L, L, lam_s=1.0, lam_e=2.0, n_probes=8, seed=11, cg_tol=1e-6
    )
    assert comm["kappa"] < 1e-4
