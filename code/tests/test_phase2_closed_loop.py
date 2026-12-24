import numpy as np

from realm.iterative_manifold import run_iterative_manifold


def _toy_spatial_data(seed: int = 11):
    rng = np.random.default_rng(seed)
    xs, ys = np.meshgrid(np.linspace(0.0, 1.0, 12), np.linspace(0.0, 1.0, 12))
    coords = np.column_stack([xs.ravel(), ys.ravel()])
    n = coords.shape[0]
    y = (coords[:, 0] > 0.5).astype(np.int64) + 2 * (coords[:, 1] > 0.5).astype(np.int64)
    X = rng.normal(0.0, 0.5, size=(n, 40))
    for c in range(4):
        X[y == c, c * 8 : (c + 1) * 8] += 1.8
    return X, coords, y


def test_a4_monotone_energy_connectivity_and_orthonormality() -> None:
    X, coords, _ = _toy_spatial_data(11)
    out = run_iterative_manifold(X, coords, variant="A4_FullClosedLoop", d=8, max_iters=6, compute_commutator=True, seed=11)
    assert out["energy_monotone"] is True
    assert out["energy_final"] <= out["energy_init"] + 1e-8
    assert out["n_components_final"] == out["n_components_init"]
    assert np.all(out["A_final"].data > 0)
    assert np.all(out["A_s_final"].data > 0)
    assert np.all(out["A_e_final"].data > 0)
    W_g = out["W_g"]
    assert float(np.linalg.norm(W_g.T @ W_g - np.eye(8))) < 1e-6
    assert out["min_pos_eigenvalue"] > 1e-6
    assert np.isfinite(out["kappa_final"]) and out["kappa_final"] >= 0.0


def test_a3_hard_prune_drops_edges_and_can_fragment() -> None:
    X, coords, _ = _toy_spatial_data(19)
    out_a3 = run_iterative_manifold(X, coords, variant="A3_HardPruneNoDamp", d=8, max_iters=5, seed=11)
    out_a4 = run_iterative_manifold(X, coords, variant="A4_FullClosedLoop", d=8, max_iters=5, seed=11)
    assert out_a3["A_final"].nnz < out_a4["A_final"].nnz


def test_prototype_macro_and_scrna_omega_zero() -> None:
    X, coords, _ = _toy_spatial_data(29)
    out_proto = run_iterative_manifold(X, coords, variant="A4_PrototypeMacro", d=8, max_iters=5, seed=11)
    assert out_proto["energy_monotone"] is True
    assert out_proto["n_components_final"] == out_proto["n_components_init"]

    out_sc = run_iterative_manifold(X, None, variant="A4_FullClosedLoop", d=8, omega=0.0, max_iters=5, seed=11)
    assert out_sc["energy_monotone"] is True
    assert out_sc["A_s_final"] is None
    assert np.all(np.isfinite(out_sc["Z"]))
    assert out_sc["Z"].shape == (X.shape[0], 8)
