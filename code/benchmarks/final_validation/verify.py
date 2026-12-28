import numpy as np
from scipy import sparse
from scipy.special import xlogy
from scipy.linalg import orthogonal_procrustes
from sklearn.utils.extmath import randomized_svd
from experimental import run_realm_cpp
from benchmark import root, save, pd
from score import test


def lap(a):
    r = 1 / np.sqrt(a.sum(1))
    return np.eye(len(a)) - r[:, None] * a * r[None, :]


def check(seed, case):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(96, 45))
    xy = rng.normal(size=(96, 2))
    kw = {}
    if case == "nonspatial":
        xy = None
    if case == "duplicates":
        x[:20] = x[0]
        xy[1:10] = xy[0]
    if case == "sparse":
        x = sparse.csr_matrix(x * (x > 0.8))
    if case == "rollback":
        kw["force_reject"] = True
    if case == "anchor":
        kw["anchor_weight"] = 0.5
    if case == "gradient":
        kw["edge_update_mode"] = "exact_grad"
    if case == "zero":
        x[:] = 0
    out = run_realm_cpp(
        x, xy, n_jobs=2, audit=True, check_connectivity=True, seed=seed, **kw
    )
    u = out["inspection"]
    z, w = out["Z"], out["W_g"]
    p = u["P"]
    assert np.all(np.isfinite(z)) and np.min(p) >= 0
    assert (
        out["energy_monotone"]
        and out["cg_converged"]
        and out["n_components_init"] == out["n_components_final"]
    )
    assert all(r["n_components"] == out["n_components_init"] for r in out["trajectory"])
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-9)
    orth = np.abs(w.T @ w - np.eye(w.shape[1])).max()
    assert orth < 1e-10
    mix = dict(e=0.4, s=0.6) if xy is not None else dict(e=1.0)
    A = {m: u["A" + m].toarray() for m in mix}
    B = {m: u["A" + m + "0"].toarray() for m in mix}
    for m, a in A.items():
        np.testing.assert_allclose(a, a.T, atol=1e-11)
        np.testing.assert_array_equal(a > 0, B[m] > 0)
    C = sum(mix[m] * A[m] for m in mix)
    C0 = sum(mix[m] * B[m] for m in mix)
    _, _, vt = randomized_svd(u["X"], n_components=30, n_iter=4, random_state=seed)
    rhs = (u["X"] @ vt[:20].T.copy()).astype(float)
    exact = np.linalg.solve(
        np.eye(len(xy) if xy is not None else len(z)) + 3.5 * lap(C0), rhs
    )
    cg = np.linalg.norm(exact - u["Z0"]) / max(1e-9, np.linalg.norm(exact))
    assert cg < 5e-6, cg
    dp = np.sum((p[:, None, :] - p[None, :, :]) ** 2, axis=2)

    def edge():
        a = sum(mix[m] * A[m] for m in mix)
        val = 3.5 * np.sum(z * (lap(a) @ z))
        for m, q in mix.items():
            t = B[m] > 0
            x, y = A[m][t], B[m][t]
            val += q * (
                u["eta_" + m] * np.sum(x * np.log(x / y) - x + y)
                + 0.5 * u["b_" + m] * np.sum(x * dp[t])
            )
        return val

    energy = (
        np.sum((u["X"].astype(float) - z @ w.T) ** 2)
        + edge()
        + u["tau"] * xlogy(p, p).sum()
    )
    for j, r in enumerate(u["r"]):
        v = u["V"][j, :r]
        t = z - u["M"][j]
        energy += 0.08 * np.sum(p[:, j, None] * (t - t @ v.T @ v) ** 2)
    if case == "anchor":
        a = u["H"].T @ u["Z0"]
        b = u["H"].T @ z
        energy += 0.5 * np.linalg.norm(b - a @ orthogonal_procrustes(a, b)[0]) ** 2
    err = abs(energy - out["energy_final"]) / max(1, abs(energy))
    assert err < 2e-6, (case, err, energy, out["energy_final"])
    D = C.sum(1)
    Y = z / np.sqrt(D[:, None])
    h = (C * (Y @ Y.T)).sum(1) / D
    errors = []
    for m, q in mix.items():
        a = A[m]
        for i, j in np.argwhere(np.triu(a) > 0.03)[:6]:
            g = (
                2
                * q
                * (
                    3.5 * (-Y[i] @ Y[j] + 0.5 * (h[i] + h[j]))
                    + 0.5 * u["b_" + m] * dp[i, j]
                    + u["eta_" + m] * np.log(a[i, j] / B[m][i, j])
                )
            )
            step = 1e-5
            start = a[i, j]
            a[i, j] = a[j, i] = start + step
            plus = edge()
            a[i, j] = a[j, i] = start - step
            minus = edge()
            a[i, j] = a[j, i] = start
            errors.append(abs((plus - minus) / (2 * step) - g))
    assert max(errors) < 1e-6, max(errors)
    if case == "rollback":
        start = run_realm_cpp(x, xy, n_jobs=2, audit=True, seed=seed, max_iters=1)
        assert out["global_rejects"] >= 1
        for key in ["Z", "W_g", "energy_final"]:
            np.testing.assert_allclose(out[key], start[key], atol=1e-10)
        for key in ["M", "P", "V", "r"]:
            np.testing.assert_allclose(u[key], start["inspection"][key], atol=1e-10)
        for key in A:
            np.testing.assert_array_equal(A[key], B[key])
    return dict(
        seed=seed,
        case=case,
        energy_rel=err,
        cg_rel=cg,
        orth=orth,
        edge_derivative_abs=max(errors),
        n_fd=len(errors),
        rollbacks=out["global_rejects"],
    )


if __name__ == "__main__":
    test()
    rows = []
    for case in [
        "full",
        "sparse",
        "nonspatial",
        "gradient",
        "anchor",
        "rollback",
        "duplicates",
        "zero",
    ]:
        for seed in [11, 19, 29, 41, 53]:
            print(case, seed, flush=True)
            rows.append(check(seed, case))
    df = pd.DataFrame(rows)
    save(df, root / "out/math.tsv")
    print(df.max())
