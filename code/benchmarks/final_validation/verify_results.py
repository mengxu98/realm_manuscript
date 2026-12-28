from pathlib import Path
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
base = here.parents[2]
d = base / "results/final_validation"
reg = base / "results/region_recovery"


def table(name):
    return pd.read_table(d / (name + ".tsv"))


for name, n in dict(
    math=40,
    development=375,
    selection=30,
    endpoints=840,
    references=2100,
    trajectories=840,
    ablations=720,
    biology=210,
    simulation=1764,
    guard_sim=756,
    guard_historical=480,
    cells=144,
    crc=1071,
    parity=20,
    by_donor=400,
).items():
    assert len(table(name)) == n, name
m = table("math")
assert m.n_fd.sum() == 450 and m.rollbacks.sum() == 5
assert m.energy_rel.max() < 2.23e-8 and m.edge_derivative_abs.max() < 1.5e-8
t = table("trajectories").sort_values(["sample", "seed", "iter"])
groups = t.groupby(["sample", "seed"])
assert groups.ngroups == 105 and groups["iter"].nunique().eq(8).all()
assert groups.energy.diff().max() < 1e-7 and t.max_cg_rel_residual.max() <= 1e-6
a = table("corrected_trajectories")
assert (
    len(a) == 80
    and a.cg_rel_residual.between(1e-10, 1e-6).all()
    and a.energy_relative_change.abs().max() < 5e-15
)
s = table("solver")
assert (
    s.runs.sum() == 840
    and s[["monotone", "cg_ok", "same_components"]].eq(s.runs, axis=0).all().all()
)
p = table("parity")
assert p.cg.max() <= 1e-6 and p.py_cg.max() <= 1e-6
assert (
    p[p.vs_python == "analysis"].rel_error.max() < 3e-15
    and p[p.vs_python == "R"].spearman.min() > 0.99
)
r = table("reproduction")
assert r.n.sum() == 640 and r[["max_abs", "ari_max"]].max().max() < 5.1e-11
sel = table("selection")
sel = sel[sel.method.isin(["low05", "low2", "local", "both", "tube", "exact"])]
assert len(sel) == 12 and not sel.groupby("method").pass_donor.all().any()
f = table("endpoints")
assert not f.duplicated(["sample", "seed", "head", "method"]).any()
f = f[(f["head"] == "leiden_estimated_k") & ~f.donor.isin(["Br5292", "HBRC1"])]
assert f["sample"].nunique() == 16 and f.donor.nunique() == 10 and len(f) == 160
metrics = ["macro", "ari", "strict12", "split", "merge", "k"]
dons = (
    f.groupby(["donor", "sample", "method"])[metrics]
    .mean()
    .groupby(["donor", "method"])
    .mean()
)
assert dons.strict12.count() == 18
means = dons.groupby("method").mean()
np.testing.assert_allclose(
    means.loc[["Initial", "REALM"]].values,
    [
        [0.387, 0.231, 0.168, 0.810, 0.706, 4.025],
        [0.434, 0.229, 0.269, 1.043, 0.630, 7.080],
    ],
    atol=0.00051,
)
tests = table("contrasts")
internal = tests[tests.family == "internal7"].set_index("metric")
ext = tests[tests.family == "comparators16"]
assert len(ext) == 16 and ext.holm.min() > 0.05 and len(internal) == 7
assert (
    internal.loc["strict12", "positive"] == 9
    and internal.loc["strict12", "holm"] < 0.028
)
for metric in metrics[:-1]:
    np.testing.assert_allclose(
        internal.loc[metric, "mean"],
        means.loc["REALM", metric] - means.loc["Initial", metric],
        atol=1e-8,
    )
matched = pd.read_table(reg / "matched.tsv").query(
    "group=='historical' and head=='shared_k'"
)
assert len(matched) == 156
pair = (
    matched.groupby(["donor", "sample", "iteration"])
    .strict12.mean()
    .groupby(["donor", "iteration"])
    .mean()
    .groupby("iteration")
    .mean()
)
np.testing.assert_allclose(pair.values, [0.286, 0.275], atol=0.00051)
g = table("guard_sim").query("sample in ['S4','S5']")
assert g.groupby("method").multi.sum().to_dict() == dict(original=72, guard=1, scan=1)
c = table("crc")
assert (
    c["sample"].nunique() == 32
    and c.drop_duplicates("sample").annotated.sum() == 137027
)
assert table("crc_changes").strict12.count() == 13
w = table("colon_whole").set_index("method")
assert w.n.eq(137048).all()
np.testing.assert_allclose(
    w.loc[["Initial", "REALM", "PCA"], "macro"], [0.503, 0.511, 0.521], atol=0.00051
)
assert table("whole1").n.sum() + table("whole2").n.sum() == 272513
print(
    "Verified archived outputs, solver checks, decisions, donor contrasts, matched counts, controls, independent section and wrappers."
)
