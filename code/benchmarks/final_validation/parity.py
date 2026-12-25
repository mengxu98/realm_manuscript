from pathlib import Path
import os,sys,subprocess,tempfile
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from scipy.linalg import orthogonal_procrustes
from realm import realm
from importlib.util import spec_from_file_location,module_from_spec
base=Path(__file__).resolve().parents[3]
spec=spec_from_file_location("analysis",base/"code/methods/realm/realm_fast.py")
analysis=module_from_spec(spec)
spec.loader.exec_module(analysis)
src = [base.parent / "py-realm/realm/csrc", base.parent / "realm/src"]
if all(s.is_dir() for s in src):
    for hdr in ("realm_core.cpp", "realm_kernels.h"):
        assert len({(s / hdr).read_bytes() for s in src}) == 1, hdr
def run(d):
    seeds=[11,19,29,41,53]
    rows=[]
    for seed in seeds:
        rng=np.random.default_rng(seed)
        xy=rng.normal(size=(300,2))
        x=np.log1p(rng.poisson(np.exp(rng.normal(size=(300,70))*.6+np.eye(3)[(xy[:,0]>.2).astype(int)+(xy[:,1]>.2).astype(int)]@rng.normal(size=(3,70))*.45)))
        np.savetxt(d/f"{seed}.tsv",np.column_stack([xy,x]),delimiter="\t")
    subprocess.run(["Rscript","--vanilla",Path(__file__).with_suffix(".R"),d],check=True)
    for seed in seeds:
        a=np.loadtxt(d/f"{seed}.tsv")
        for sp in (0,1):
            data=np.loadtxt(d/f"r{seed}_{sp}.tsv")
            args=dict(d=12,seed=seed,check_connectivity=True,cores=2,omega=sp*.6)
            xy=a[:,:2].copy() if sp else None
            p=realm(a[:,2:].copy(),coords=xy,**args)
            v=analysis.run_realm_cpp(a[:,2:].copy(),coords=xy,d=12,seed=seed,check_connectivity=True,n_jobs=2,omega=sp*.6)
            assert p.energy_monotone and p.n_components_final==p.n_components_init and p.cg_converged
            assert v["energy_monotone"] and v["cg_converged"]
            z=p.embedding
            for label,q,e,cg,orth in [("R",data[:,:12],*data[0,12:]),("analysis",v["Z"],v["energy_final"],v["max_cg_rel_residual"],np.abs(v["W_g"].T@v["W_g"]-np.eye(12)).max())]:
                rows.append(dict(seed=seed,spatial=sp,vs_python=label,spearman=spearmanr(pdist(z),pdist(q)).statistic,rel_error=np.linalg.norm(q@orthogonal_procrustes(q,z)[0]-z)/np.linalg.norm(z),energy=e,py_energy=p.energy_final,cg=cg,py_cg=p.max_cg_rel_residual,orth=orth,py_orth=np.abs(p.gene_basis.T@p.gene_basis-np.eye(12)).max()))
    df=pd.DataFrame(rows)
    print(df.groupby(["vs_python","spatial"])[["spearman","rel_error"]].agg(["min","max"]))
    df.to_csv(base/"results/final_validation/parity.tsv",sep="\t",index=False)
with tempfile.TemporaryDirectory() as folder:
    run(Path(folder))
