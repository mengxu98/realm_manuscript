from pathlib import Path
import os

folder = Path(__file__).resolve().parent
base = (
    Path(os.environ.get("REALM_ROOT", str(Path(__file__).resolve().parents[3])))
    / "code/methods/realm"
)
src = base / "realm_fast.py"
s = src.read_text()


def change(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)


change(
    "    return_edge_history: bool = False,",
    """    anchor_weight=0.0,
    anchor_steps=4,
    gate=None,
    audit=False,
    force_reject=False,
    return_edge_history: bool = False,""",
)
change(
    "    energy_prev, e_edge_cur = _full_energy_with_edge(",
    """    if anchor_weight:
        assert anchor_weight>0 and rho_node is None and single_cg_per_round
        B=sparse.csr_matrix((wu_cur.copy(),u_indices,u_indptr),shape=(n,n))
        S=sparse.diags(1/np.sqrt(B.sum(axis=1).A1))
        H=S@B@S
        low=Z_cur.copy()
        for _ in range(anchor_steps):
            low=.5*(low+H@low)
        U,sv,_=np.linalg.svd(low,full_matrices=False)
        U=U[:,sv>max(1e-10,sv[0]*1e-7)]
        anchor=U.T@Z_cur

    def anchor_residual(Z):
        q=U.T@Z
        return q-anchor@_polar_orthonormal(anchor.T@q)

    energy_prev, e_edge_cur = _full_energy_with_edge(""",
)
change(
    "        return recon + e_edge + e_mac + e_bh + e_ba, e_edge",
    """        loss=anchor_weight*np.sum(anchor_residual(Z)**2) if anchor_weight else 0.
        return recon + e_edge + e_mac + e_bh + e_ba + loss, e_edge""",
)
change(
    "    edge_attempts = 0",
    """    if gate is not None:
        ge=gate(e_indptr,e_indices)
        gs=gate(s_indptr,s_indices) if has_spatial else None
    initial=Z_cur.copy() if audit else None
    edge_attempts = 0""",
)
change(
    "            e0_edge = e_edge_cur",
    """            if gate is not None:
                we_cand[:]=we0+ge*(we_cand-we0)
                if has_spatial:
                    ws_cand[:]=ws0+gs*(ws_cand-ws0)
            e0_edge = e_edge_cur""",
)
change(
    "        Z_next, res_a, it_a = _solve_cg(wu_next, rhs, gamma_eff,",
    """        if anchor_weight:
            rhs=rhs+anchor_weight*(Z_cur-U@anchor_residual(Z_cur))
        Z_next, res_a, it_a = _solve_cg(wu_next, rhs, gamma_eff+anchor_weight,""",
)
change(
    "        if not accepted_global:", "        if force_reject or not accepted_global:"
)
change(
    '        "Z": Z_out,',
    """        "inspection": dict(X=X_data,P=P_cur,M=M_cur,V=V_cur,r=r_effs_cur,Ae=sparse.csr_matrix((we_cur,e_indices,e_indptr),shape=(n,n)),As=sparse.csr_matrix((ws_cur,s_indices,s_indptr),shape=(n,n)) if has_spatial else None,Ae0=Ae0,As0=As0,eta_e=eta_e,eta_s=eta_s,b_e=b_e,b_s=b_s,tau=tau_p,Z0=initial,H=U if anchor_weight else None) if audit else None,
        "Z": Z_out,""",
)
compile(s, "experimental.py", "exec")
(folder / "experimental.py").write_text(s)
