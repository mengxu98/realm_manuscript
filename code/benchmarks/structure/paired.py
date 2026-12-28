from scan import (
    ProcessPoolExecutor,
    get_context,
    Path,
    pd,
    np,
    inputs,
    seeds,
    load,
    options,
    run_realm_cpp,
    graph_edges,
    components,
    partitions,
    grid,
    metrics,
    save,
)


def paired(job):
    item, seed = job
    p, donor, _ = item
    file = Path("paired") / f"{p.stem}_{seed}.tsv"
    if file.exists():
        return pd.read_table(file)
    x, xy, y, _ = load(item)
    edges = graph_edges(xy)
    comp = components(y, edges)
    rows = []
    for tag in ("full", "fixedrank", "uncoupled", "no_basis", "no_affine", "no_edges"):
        kw = {"update_edges": False} if tag == "no_edges" else options(tag, x, seed)
        out = run_realm_cpp(x, xy, seed=seed, n_jobs=2, **kw)
        assert (
            out["energy_monotone"]
            and out["cg_converged"]
            and out["n_components_init"] == out["n_components_final"]
        )
        for r, pred, sil in partitions(out["Z"], seed, grid):
            rows.append(
                dict(
                    sample=p.stem,
                    donor=donor,
                    seed=seed,
                    method=tag,
                    resolution=r,
                    sil=sil,
                    **metrics(y, pred, edges, comp),
                )
            )
    df = pd.DataFrame(rows)
    save(df, file)
    print(p.stem, seed, flush=True)
    return df


if __name__ == "__main__":
    Path("paired").mkdir(exist_ok=True)
    jobs = [(j, s) for j in inputs() if j[1] not in ("HBRC1", "Br5292") for s in seeds]
    jobs.sort(key=lambda x: -x[0][0].stat().st_size)
    with ProcessPoolExecutor(max_workers=8, mp_context=get_context("spawn")) as pool:
        df = pd.concat(pool.map(paired, jobs), ignore_index=True)
    assert len(df) == 5760
    save(df, Path("paired.tsv"))
