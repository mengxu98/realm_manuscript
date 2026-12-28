import numpy as np
from benchmark import ad, root, save, matrix, pd
from experimental import run_realm_cpp
import os
from pathlib import Path

base = Path(
    os.environ.get("REALM_OUT_DIR", str(root.parents[2] / "results/benchmark_runs"))
)
proc = (
    Path(os.environ.get("REALM_DATA_ROOT", str(root.parents[2] / "data"))) / "processed"
)
df = pd.read_table(base / "spatial_all_raw.tsv")
old = pd.read_table(base / "convergence_trajectories.tsv")
spec = [
    ("mouse_brain_ant1", "mouse_brain_ant1", None),
    ("xenium_rep1_roi", "xenium_rep1_tumor_roi", None),
    ("melanoma_thrane", "melanoma_thrane", None),
    ("starmap_by3", "starmap_mouse_visual_cortex_by3", None),
    ("HBRC1", "hbrc1_visium_blockA_sec1", 19),
    ("HER2_H1", "her2st_H1", 19),
    ("DLPFC_151673", "maynard_dlpfc_151673", 19),
    ("paul15", "paul15_scrna_secondary", 29),
    ("pbmc3k", "pbmc3k_scrna_human", 29),
    ("xenium_rep1_ws", "xenium_rep1_ws", 19),
]
rows = []
for tag, s, seed in spec:
    if seed is None:
        a = df[
            (df.slice_id == s)
            & (df.method == "CLARIM")
            & (df.clustering_head == "leiden_exact_k")
        ].sort_values("macro_f1")
        seed = int(a.iloc[len(a) // 2].seed) if len(a) else 29
    files = [
        p
        for p in proc.glob("*/" + s + ".h5ad")
        if p.parent.name
        in {
            "tier1_dev",
            "tier2_ext_her2st",
            "tier2_heldout_validation",
            "tier3_ext_xenium_breast",
            "tier3_ext_new_cohorts",
            "tier3_ext_crossplatform",
            "tier3_locked_test_and_controls",
        }
    ]
    assert len(files) == 1, files
    a = ad.read_h5ad(files[0])
    x = matrix(
        a.X[:, a.var.highly_variable.values.astype(bool)]
        if "highly_variable" in a.var
        else a.X
    )
    xy = (
        np.asarray(a.obsm["spatial"], float)
        if tag not in ("paul15", "pbmc3k")
        else None
    )
    res = run_realm_cpp(
        x, xy, omega=0.6 if xy is not None else 0.0, seed=seed, n_jobs=8
    )
    assert res["cg_converged"] and res["energy_monotone"]
    for t in res["trajectory"]:
        rows.append(
            dict(
                cohort=tag,
                seed=seed,
                iter=t["iter"],
                energy=t["energy"],
                rel_energy=t["energy"] / res["energy_init"],
                cg_rel_residual=t["max_cg_rel_residual"],
            )
        )
    print(tag, seed, res["wall_seconds"], flush=True)
r = pd.DataFrame(rows)
comp = r.merge(
    old, on=["cohort", "iter"], suffixes=("", "_legacy"), how="outer", validate="1:1"
)
assert len(comp) == len(old) == len(r) == 80 and (comp.cg_rel_residual > 0).all()
comp["energy_relative_change"] = abs(comp.energy / comp.energy_legacy - 1)
print(comp.groupby("cohort").energy_relative_change.max())
save(comp, root / "out/corrected_trajectories.tsv")
