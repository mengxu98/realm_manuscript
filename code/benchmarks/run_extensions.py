import argparse
from hashlib import sha256
from pathlib import Path

import anndata as ad
import g5_protocol as g
import numpy as np
import pandas as pd
import realm
from check_environment import feature_mask, require_frozen_realm
from prepare_g5_replay import INTERNAL, tiles
from run_unified_g5 import _edge_stats, _extract_matrix
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.special import entr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

SEEDS = (11, 19, 29, 41, 53)
BUDGETS = (0, 1, 2, 3, 5, 7, 15, 30)
METHODS = (
    "REALM",
    "Initial",
    "PCA",
    "GraphPCA",
    "BANKSY_0.2",
    "BANKSY_0.8",
    "CellCharter",
    "Tessera",
)
PANELS = {
    "brain": "RELN MOBP PCP4 CUX2 RORB LAMP5 BCL11B TLE4 SNAP25 MBP".split(),
    "breast": "EPCAM KRT8 KRT18 COL1A1 CD3D PTPRC COL3A1 PECAM1".split(),
}


def digest(a):
    return sha256(a.tobytes()).hexdigest()


def save(out, name, rows):
    pd.DataFrame(rows).to_csv(out / (name + ".tsv"), sep="\t", index=False, mode="x")


def fit(x, xy, seed, **options):
    result = realm.realm(
        x, coords=xy, d=20, seed=seed, cores=1, check_connectivity=True, **options
    )
    if not (
        result.cg_converged
        and result.energy_monotone
        and result.n_components_init == result.n_components_final
    ):
        raise RuntimeError("Fit did not preserve solver and graph invariants")
    return result


def classes(y, p):
    p = np.unique(p, return_inverse=True)[1]
    t = np.bincount(
        y * (p.max() + 1) + p, minlength=(y.max() + 1) * (p.max() + 1)
    ).reshape(-1, p.max() + 1)
    a, b = linear_sum_assignment(-t.T)
    f = np.zeros(len(t))
    f[b] = 2 * t[b, a] / (t.sum(1)[b] + t.sum(0)[a])
    en = entr(t / t.sum()).sum()
    return dict(
        k=t.shape[1],
        k_true=t.shape[0],
        macro=f.mean(),
        ari=adjusted_rand_score(y, p),
        nmi=normalized_mutual_info_score(y, p),
        split=en - entr(t.sum(1) / t.sum()).sum(),
        merge=en - entr(t.sum(0) / t.sum()).sum(),
    )


def configurations(lam):
    out = {"default": {}}
    for name, base in [
        ("lam", lam),
        ("gamma", 0.15),
        ("beta", 0.5),
        ("eta_e", 3.0),
        ("eta_s", 5.0),
    ]:
        for scale in [0.5, 2.0]:
            key = "tilde_" + name if name.startswith("eta_") else name
            out[f"{name}_{scale}x"] = {key: base * scale}
    for om in [0.4, 0.8]:
        out[f"omega_{om}"] = {"omega": om}
    return out


def trajectory(data, out, meta):
    X, xy, y = _extract_matrix(data)
    x = np.ascontiguousarray(X)
    y = np.unique(y, return_inverse=True)[1]
    state = sha256()
    for arr in (np.asarray(data.obs_names, dtype=str), x, xy, y):
        state.update(arr.tobytes())
    info = dict(**meta, input_hash=state.hexdigest())
    seed = meta["seed"]
    base = fit(x, xy, seed, return_graphs=True)
    initial = fit(x, xy, seed, return_graphs=True, **INTERNAL["Initial"])
    init = _edge_stats(initial.expression_affinity, y)[0]
    budgets = {
        r: dict(max_iters=r + 1, energy_tol=0.0, dual_readout="zm_z" if r else "none")
        for r in BUDGETS
    }
    for part, settings in [("traj", budgets), ("sens", configurations(base.lam_eff))]:
        rows = []
        hist = []
        labels = {}
        for setting, kw in settings.items():
            f = (
                base
                if setting == "default"
                else fit(x, xy, seed, return_graphs=True, **kw)
            )
            if part == "traj" and f.n_iters_run != setting:
                raise RuntimeError(("update budget", setting))
            a, _, ce = _edge_stats(f.expression_affinity, y)
            b, _, cs = _edge_stats(f.spatial_affinity, y)
            z = f.embedding
            p, _, res, _, _ = g.predict(
                z, g.fuzzy_graph(z, seed=seed), "auto_leiden", seed
            )
            p = p.astype("<i4")
            labels[str(setting)] = p
            key = {"round": setting} if part == "traj" else {"cfg": setting}
            for q in f.trajectory:
                i = q["iter"]
                tol = (
                    1e-5
                    if i == kw.get("max_iters", 6) - 1
                    else (0.002 if i in [1, 2] else 0.0005)
                )
                hist.append(dict(**info, **key, **q, tol=tol))
            metrics = classes(y, p)
            if part == "traj":
                metrics["auto_f1"] = metrics.pop("macro")
                metrics["auto_ari"] = metrics.pop("ari")
            rows.append(
                dict(
                    **info,
                    **key,
                    auroc_0=init,
                    auroc_e=a,
                    delta_auroc=a - init,
                    ce=ce,
                    auroc_s=b,
                    cs=cs,
                    omega=f.omega_eff,
                    lam=f.lam_eff,
                    mono=int(f.energy_monotone),
                    cg_ok=int(f.cg_converged),
                    comp_ok=int(len(set(q["n_components"] for q in f.trajectory)) == 1),
                    edge_rej=sum(q["edge_step"] == 0 for q in f.trajectory[1:]),
                    rollback=sum(q["rollback"] for q in f.trajectory),
                    iterations=f.n_iters_run,
                    emb_sha=digest(z),
                    label_sha=digest(p),
                    resolution=res,
                    **metrics,
                )
            )
        np.savez(out / (part + ".npz"), **labels)
        save(out, part + "_history", hist)
        save(out, part, rows)


def folds(xy):
    a = np.clip(
        ((xy - xy.min(0)) / np.maximum(np.ptp(xy, axis=0), 1e-9) * 4).astype(int), 0, 3
    )
    return {
        "grid": (a[:, 0] + 2 * a[:, 1]) % 4,
        "quadrants": (a[:, 0] // 2) + 2 * (a[:, 1] // 2),
    }


def predict_blocks(v, p, f):
    totals = []
    for k in range(4):
        te = f == k
        tr = ~te
        if not te.any() or not tr.any():
            raise ValueError("Empty spatial fold")
        t = p[tr]
        m = p.max() + 1
        sums = np.zeros((m, v.shape[1]))
        np.add.at(sums, t, v[tr])
        count = np.bincount(t, minlength=m)
        null = v[tr].mean(axis=0)
        mu = np.broadcast_to(null, sums.shape).copy()
        mu[count > 0] = sums[count > 0] / count[count > 0, None]
        totals.append(
            dict(
                fold=k,
                n_test=te.sum(),
                fallback=(count[p[te]] == 0).sum(),
                sse=((v[te] - mu[p[te]]) ** 2).sum(),
                null_sse=((v[te] - null) ** 2).sum(),
            )
        )
    den = sum(z["null_sse"] for z in totals)
    if not den > 0:
        raise ValueError("Undefined R2 for constant targets")
    return 1 - sum(z["sse"] for z in totals) / den, totals


def marker_inputs(data, kind):
    hold = np.asarray(data.var_names.isin(PANELS[kind]))
    if not hold.any() or not data.var_names.is_unique:
        raise ValueError("Missing markers or ambiguous feature names")
    counts = sparse.csr_matrix(data.layers["raw_counts"], dtype=float)
    denom = np.maximum(1.0, counts[:, ~hold].sum(1).A1)
    X = (sparse.diags(1e4 / denom) @ counts[:, ~hold]).tocsr()
    X.data = np.log1p(X.data)
    var = X.multiply(X).mean(0).A1 - X.mean(0).A1 ** 2
    pick = np.argsort(-var, kind="stable")[:2000]
    x = np.asarray(X[:, pick].toarray(), float)
    v = np.log1p(counts[:, hold].toarray() * (1e4 / denom[:, None]))
    return x, v


def blocked(data, out, info):
    xy = np.asarray(data.obsm["spatial"], float)
    kind = "brain" if info["donor"].startswith("Br") else "breast"
    x, v = marker_inputs(data, kind)
    rows = []
    details = []
    labels = {}
    seed = info["seed"]
    for method in ("REALM", "Initial", "Init_dual"):
        z = fit(x, xy, seed, **INTERNAL[method]).embedding
        p = g.predict(z, g.fuzzy_graph(z, seed=seed), "auto_leiden", seed)[0].astype(
            np.int32
        )
        k = len(np.unique(p))
        sp = (
            KMeans(n_clusters=k, n_init=10, random_state=seed)
            .fit_predict(xy)
            .astype(np.int32)
        )
        if k < 2 or len(np.unique(sp)) != k:
            raise ValueError("Invalid matched cluster count")
        for scheme, f in folds(xy).items():
            meta = dict(
                sample=info["sample"],
                donor=info["donor"],
                kind=kind,
                seed=seed,
                method=method,
                k=k,
                scheme=scheme,
            )
            vals = {}
            for lab, key in [(p, "r2"), (sp, "coord_r2")]:
                vals[key], stats = predict_blocks(v, lab, f)
                for d in stats:
                    details.append(dict(**meta, score=key, **d))
                labels[f"{method}_{seed}_{key}"] = lab
            rows.append(dict(**meta, **vals, sha=digest(p), coord_sha=digest(sp)))
    np.savez(out / "blocked.npz", **labels)
    save(out, "blocked_folds", details)
    save(out, "blocked_scores", rows)


def whole(data, out, slide, method, seed):
    hv = feature_mask(data)
    st = feature_mask(data, "stavag_heldout")
    if np.any(hv & st) or not st.any():
        raise ValueError("Invalid held-out gene panel")

    def matrix(cols):
        m = data.X[:, cols]
        return np.asarray(
            m.toarray() if sparse.issparse(m) else m, dtype=float, order="C"
        )

    x = matrix(hv)
    xy = np.asarray(data.obsm["spatial"], float, order="C")
    y = np.unique(data.obs.domain.astype(str).to_numpy(), return_inverse=True)[1]
    hold = matrix(st)
    if len(np.unique(y)) != 17:
        raise ValueError("Expected 17 Xenium classes")
    idx = None
    if method in ("REALM", "Initial"):
        z = fit(x.astype(np.float32), xy, seed, **INTERNAL[method]).embedding
    elif method.startswith("BANKSY") or method == "GraphPCA":
        from baselines.spatial_linear import run_banksy, run_graphpca

        if method == "GraphPCA":
            z = run_graphpca(x, xy, lam=2.0, k_spat=6, d=20, seed=seed)["Z"]
        else:
            z = run_banksy(
                x, xy, lam_m=float(method.split("_")[1]), k_geom=15, d=20, seed=seed
            )["Z"]
    elif method in ("PCA", "CellCharter", "Tessera"):
        z = PCA(n_components=20, random_state=seed).fit_transform(x)
        if method == "CellCharter":
            from region_recovery.reference import cellcharter, delaunay

            z = StandardScaler().fit_transform(
                cellcharter()(delaunay(xy), z, [0, 1, 2, 3], ["mean"])
            )
        elif method == "Tessera":
            idx, z = tiles(xy, z, seed, out)
    else:
        raise ValueError(method)
    z = np.asarray(z, float)
    graph = g.fuzzy_graph(z, seed=seed)
    rows = []
    for head in g.HEADS:
        p, raw, res, sil, post = g.predict(z, graph, head, seed, 17)
        p = (p if idx is None else p[idx]).astype("<i4")
        np.save(out / (head + ".npy"), p)
        score = predict_blocks(hold, p, folds(xy)["grid"])[0]
        rows.append(
            dict(
                slide=slide,
                method=method,
                seed=seed,
                protocol=head,
                emb_sha=digest(z),
                label_sha=digest(p),
                raw_k=raw,
                res=res,
                sil=sil,
                post=post,
                heldout_r2=score,
                **classes(y, p),
            )
        )
    save(out, "whole", rows)


def main():
    from graph_readout.run_gpu import get_all_26_slices

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("trajectory", "blocked", "whole"))
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sample")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--method", choices=METHODS)
    args = parser.parse_args()
    require_frozen_realm()
    if args.mode == "whole":
        if args.seed and args.seed not in SEEDS[:3]:
            parser.error("Whole slides use seeds 11, 19 and 29")
        jobs = [
            (
                f"Xenium_Rep{j}_WS",
                "Xenium",
                "",
                args.processed / "tier3_ext_xenium_breast" / f"xenium_rep{j}_ws.h5ad",
            )
            for j in (1, 2)
        ]
    else:
        if args.method:
            parser.error("--method applies only to whole slides")
        cohorts = (
            {"DLPFC_noncal", "HER2st"}
            if args.mode == "blocked"
            else {"DLPFC_noncal", "DLPFC_cal", "HBRC1", "HER2st"}
        )
        jobs = [job for job in get_all_26_slices(args.processed) if job[1] in cohorts]
        if len(jobs) != (16 if args.mode == "blocked" else 21):
            raise ValueError("Unexpected section count")
    if args.sample:
        jobs = [job for job in jobs if job[0] == args.sample]
    if not jobs:
        parser.error("Unknown sample for this experiment")
    for sample, cohort, donor, path in jobs:
        if not path.is_file():
            raise FileNotFoundError(path)
    args.out.mkdir(parents=True, exist_ok=False)
    for sample, cohort, donor, path in jobs:
        data = ad.read_h5ad(path)
        for seed in (
            [args.seed] if args.seed else SEEDS[:3] if args.mode == "whole" else SEEDS
        ):
            folder = args.out / f"{sample}__{seed}"
            folder.mkdir()
            if args.mode == "whole":
                for method in [args.method] if args.method else METHODS:
                    (folder / method).mkdir()
                    whole(data, folder / method, sample, method, seed)
            else:
                runner = blocked if args.mode == "blocked" else trajectory
                runner(
                    data,
                    folder,
                    dict(sample=sample, cohort=cohort, donor=donor, seed=seed),
                )
            print(sample, seed, flush=True)
        del data


if __name__ == "__main__":
    main()
