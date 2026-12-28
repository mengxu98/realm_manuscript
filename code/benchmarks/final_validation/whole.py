import os
import sys
import time
import resource
from pathlib import Path
import numpy as np
from benchmark import ad, root, save, matrix, pd, cluster_embedding, heads
from extension import classes
from experimental import run_realm_cpp, _load_realm_cpp_lib

rep = int(sys.argv[1])
data_root = Path(
    os.environ.get("REALM_DATA_ROOT", str(Path(__file__).resolve().parents[3] / "data"))
)
source = data_root / f"processed/tier3_ext_xenium_breast/xenium_rep{rep}_ws.h5ad"
_load_realm_cpp_lib()
start = time.monotonic()
a = ad.read_h5ad(source)
x = matrix(a.X[:, a.var.highly_variable.values.astype(bool)])
xy = np.asarray(a.obsm["spatial"], float)
y = np.unique(a.obs.domain.astype(str), return_inverse=True)[1]
before = time.monotonic()
res = run_realm_cpp(x, xy, seed=11, n_jobs=8, check_connectivity=True)
end = time.monotonic()
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
assert (
    res["energy_monotone"]
    and res["cg_converged"]
    and res["n_components_init"] == res["n_components_final"]
)
print("embedded", rep, end - before, rss, flush=True)
p, meta = cluster_embedding(res["Z"], mode=heads[0], seed=11)
done = time.monotonic()
row = dict(
    section=rep,
    n=len(y),
    features=x.shape[1],
    load_s=before - start,
    embed_s=end - before,
    cluster_s=done - end,
    elapsed_s=done - start,
    embed_rss_mib=rss,
    total_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    seed=11,
    resolution=meta["selected_resolution"],
    **classes(y, p),
)
print(row, flush=True)
save(pd.DataFrame([row]), root / f"out/whole{rep}.tsv")
