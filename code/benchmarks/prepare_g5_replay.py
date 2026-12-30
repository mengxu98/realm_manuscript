import argparse
import hashlib
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

import anndata as ad
import numpy as np
import pandas as pd
import realm
from check_environment import feature_mask, require_frozen_realm
from graph_readout.run_gpu import SEEDS, get_all_26_slices
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

CORE = {"HBRC1", "DLPFC_cal", "DLPFC_noncal", "HER2st"}
INTERNAL = {
    "REALM": {},
    "Initial": dict(max_iters=1, dual_readout="none"),
    "Init_dual": dict(max_iters=1, dual_readout="zm_z"),
    "Fixed_v1": dict(omega=0.6, lam=3.5, k_spat=6),
}
ABLATIONS = {
    "Core_noDual": dict(dual_readout="none"),
    "Dual_XWg": dict(dual_readout="zm_xwg"),
    "Edge_basis": dict(use_macro=False, beta=0.0, p_inner_steps=0),
    "Centroid": dict(subspace_rank=0),
    "No_Schatten": dict(schatten_kappa_lam=0.0),
    "No_EB": dict(eb_shrink=0.0),
    "No_Gate": dict(spatial_gate_eta=0.0),
}
CORE_ONLY = {
    "Frozen_P0": dict(p_inner_steps=0, freeze_p=True),
    "Uncoupled": dict(beta=0.0),
    "Fixed_graph": dict(max_iters=20, update_edges=False),
}


def tiles(xy, pcs, seed, parent):
    worker = Path(__file__).parent / "tessera_comparison/run_tessera_single.R"
    with TemporaryDirectory(dir=parent) as tmp:
        path = Path(tmp)
        np.savetxt(path / "coords.tsv", xy, fmt="%.10g")
        np.ascontiguousarray(pcs, dtype=np.float64).tofile(path / "emb.bin")
        subprocess.run(
            [
                os.environ["TESSERA_RSCRIPT"],
                "--vanilla",
                worker,
                path,
                str(len(xy)),
                str(pcs.shape[1]),
                str(seed),
                "50",
                "5",
                path,
                os.environ["TESSERA_R_LIB"],
            ],
            check=True,
            env={**os.environ, "R_DATATABLE_NUM_THREADS": "1"},
        )
        m = pd.read_table(path / "meta.tsv").iloc[0]
        if str(m.tessera_version) != "0.1.13":
            raise ValueError(f"Unexpected Tessera version: {m.tessera_version}")
        idx = np.fromfile(path / "cell_tile.bin", np.int32)
        z = np.fromfile(path / "tile_pcs.bin").reshape(
            int(m.n_tiles_total), int(m.d_out)
        )
        if len(idx) != len(xy) or not np.array_equal(np.unique(idx), np.arange(len(z))):
            raise ValueError("Tessera cell coverage failed")
        return idx, z


def generate(spec, args):
    sample, cohort, donor, source = spec
    a = ad.read_h5ad(source)
    raw = a.X[:, feature_mask(a)]
    x = np.asarray(
        raw.toarray() if sparse.issparse(raw) else raw, dtype=np.float64, order="C"
    )
    xy = np.asarray(a.obsm["spatial"], dtype=np.float64)
    y = np.unique(a.obs.domain.astype(str).to_numpy(), return_inverse=True)[1]
    ids = np.asarray(a.obs_names, dtype=str)
    state = hashlib.sha256()
    for arr in (ids, x, xy, y):
        state.update(arr.tobytes())
    meta = dict(
        sample=sample,
        donor=donor,
        cohort=cohort,
        input_hash=state.hexdigest(),
        xy=xy,
        y=y,
        ids=ids,
    )
    is_core = cohort in CORE
    if args.group == "external":
        from region_recovery.reference import Run_GPCA, cellcharter, delaunay

        platform = "ST" if cohort in {"HER2st", "Melanoma"} else "Visium"
        gp, _ = Run_GPCA(
            ad.AnnData(x - x.mean(0)),
            location=xy,
            platform=platform,
            n_components=20,
            mode="exact",
            _lambda=0.5,
        )
        adj, agg = delaunay(xy), cellcharter()
        banks = (args.core_banks if is_core else args.extra_banks) / sample
    for seed in SEEDS:
        target = args.out / args.group / f"{sample}__{seed}.npz"
        if target.exists():
            with np.load(target) as saved:
                if (
                    saved["input_hash"].item() != meta["input_hash"]
                    or saved["version"].item() != realm.__version__
                    or "implementation" not in saved
                    or saved["implementation"].item() != args.implementation
                    or saved["seed"].item() != seed
                ):
                    raise ValueError(target)
            continue
        payload = dict(
            **meta,
            seed=seed,
            version=realm.__version__,
            implementation=args.implementation,
        )
        if args.group == "external":
            pcs = PCA(n_components=20, random_state=seed).fit_transform(x)
            payload["PCA"] = pcs
            payload["GraphPCA"] = np.asarray(gp, dtype=np.float64)
            payload["CellCharter"] = StandardScaler().fit_transform(
                agg(adj, pcs, [0, 1, 2, 3], ["mean"])
            )
            for lam in (0.2, 0.8):
                bank = banks / f"bank{lam}_{seed}.bin"
                payload[f"BANKSY_{lam}"] = np.fromfile(bank).reshape(len(x), 20)
            payload["tile_index"], payload["Tessera"] = tiles(xy, pcs, seed, args.out)
        else:
            cfg = (
                INTERNAL
                if args.group == "internal"
                else ABLATIONS | (CORE_ONLY if is_core else {})
            )
            for method, opts in cfg.items():
                fit = realm.realm(
                    x,
                    coords=xy,
                    seed=seed,
                    d=20,
                    cores=2,
                    check_connectivity=True,
                    **opts,
                )
                payload[method] = fit.embedding
                if method == "REALM":
                    payload.update(
                        energy=fit.energy_final, omega=fit.omega_eff, lam=fit.lam_eff
                    )
        tmp = target.with_suffix(".partial.npz")
        np.savez(tmp, **payload)
        tmp.replace(target)
        print(args.group, sample, seed, flush=True)
    return sample


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--processed", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--group", choices=("internal", "external", "ablations"), required=True
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--core-banks", type=Path)
    p.add_argument("--extra-banks", type=Path)
    args = p.parse_args()
    args.implementation = require_frozen_realm()
    if args.group == "external" and (not args.core_banks or not args.extra_banks):
        p.error("Both BANKSY cache directories are required")
    (args.out / args.group).mkdir(exist_ok=True, parents=True)
    specs = get_all_26_slices(args.processed)
    if len(specs) != 26 or not all(s[-1].is_file() for s in specs):
        raise FileNotFoundError([s[-1] for s in specs if not s[-1].is_file()])
    with ProcessPoolExecutor(args.workers) as pool:
        for fut in as_completed([pool.submit(generate, spec, args) for spec in specs]):
            print("DONE", fut.result(), flush=True)


if __name__ == "__main__":
    main()
