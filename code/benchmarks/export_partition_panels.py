import argparse
from hashlib import sha256
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import kruskal

from check_environment import feature_mask
from g5_protocol import HEADS
from graph_readout.run_gpu import get_all_26_slices, score_partition
from run_extensions import METHODS

SEEDS = [11, 19, 29, 41, 53]
BASE = ["GraphPCA", "BANKSY_0.2", "CellCharter", "Initial", "REALM"]
HB = "hbrc1_visium_blockA_sec1"
STAR = "starmap_visual_cortex"
MOUSE = "mouse_brain_ant1"
MARKERS = {
    HB: "KRT8 TFF3 CD74 IGFBP4".split(),
    "her2st_H1": "ERBB2 KRT8 KRT18 KRT19 MUC1 FASN CD74 IGHG1 CD3D COL1A1 FABP4".split(),
}


def targets():
    for sample in (HB, "her2st_H1", MOUSE):
        yield (
            sample,
            "auto_leiden",
            ["GraphPCA", "GraphST", "STAGATE", "Tessera", "Initial", "REALM"],
        )
    yield STAR, "auto_leiden", ["GraphPCA", "BANKSY_0.2", "REALM"]
    for sid in ("G2", "C1", "A1", "B1"):
        yield (
            "her2st_" + sid,
            "exact_leiden",
            ["CellCharter", "GraphPCA", "Fixed_graph", "REALM"],
        )
    for sid in ("151670", "151675"):
        yield "maynard_dlpfc_" + sid, "gmm_oracle_k", BASE
    for s in (MOUSE, STAR, "xenium_rep1_roi", "xenium_rep2_roi"):
        yield s, "exact_leiden", BASE
    yield "melanoma_thrane", "exact_leiden", BASE[:3] + ["Edge_basis", "REALM"]
    for i in (1, 2):
        yield f"Xenium_Rep{i}_WS", "kmeans_oracle_k", BASE


def group(method, readout, name):
    if method in ("REALM", "Initial"):
        return "internal"
    if method in ("GraphST", "STAGATE"):
        return method
    if method in ("Fixed_graph", "Edge_basis"):
        if (readout / "ablations" / name).exists() or (
            readout / "internal" / name / "receipt.json"
        ).is_file():
            return "ablations"
        return "internal"
    return "external"


def digest(a):
    return sha256(a.tobytes()).hexdigest()


def add_markers(a, sample, pred, domains, y, arrays, stats, dots):
    _, p = np.unique(pred, return_inverse=True)
    counts = np.zeros((p.max() + 1, len(domains)), int)
    np.add.at(counts, (p, y), 1)
    r, c = linear_sum_assignment(-counts)
    mask = feature_mask(a)
    for gene in MARKERS[sample]:
        if gene not in a.var_names:
            raise ValueError((sample, gene))
        hvg = int(mask[a.var_names.get_loc(gene)])
        if sample == HB and hvg:
            raise ValueError((sample, gene, "HVG"))
        v = a.obs_vector(gene).astype(float)
        arrays[sample + "__marker_" + gene] = v
        h, prob = kruskal(*(v[p == i] for i in range(len(counts))))
        stats.append(
            dict(
                sample=sample,
                gene=gene,
                is_hvg=hvg,
                k=len(counts),
                H=h,
                pval=prob,
                labels_sha256=digest(pred),
            )
        )
        if sample == "her2st_H1":
            for i, j in zip(r, c):
                if not counts[i, j]:
                    continue
                vals = v[p == i]
                dots.append(
                    dict(
                        domain=domains[j],
                        gene=gene,
                        is_hvg=hvg,
                        mean_expr=vals.mean(),
                        pct_expr=(vals > 0).mean(),
                        n=len(vals),
                        labels_sha256=digest(pred),
                    )
                )


def whole_scores(root):
    archived = root / "audit/ws_scores.tsv"
    expected = {
        (f"Xenium_Rep{j}_WS", seed, method, head)
        for j in (1, 2)
        for seed in SEEDS[:3]
        for method in METHODS
        for head in HEADS
    }
    tables = sorted(root.glob("*__*/*/whole.tsv"))
    if archived.is_file():
        if tables:
            raise ValueError(f"Mixed whole-slide layouts in {root}")
        scores = pd.read_table(archived)
        scores["source"] = [
            f"ws/{1 if row.slide == 'Xenium_Rep1_WS' else 2}_{row.method}_{row.seed}_{row.protocol}.npy"
            for row in scores.itertuples()
        ]
    else:
        frames = []
        for table in tables:
            frame = pd.read_table(table)
            for row in frame.itertuples():
                folder = root / f"{row.slide}__{row.seed}" / row.method
                if folder != table.parent:
                    raise ValueError(f"Whole-slide identity mismatch in {table}")
            frame["source"] = [
                str(table.parent.relative_to(root) / f"{head}.npy")
                for head in frame.protocol
            ]
            frames.append(frame)
        if not frames:
            raise ValueError(f"No whole-slide scores in {root}")
        scores = pd.concat(frames, ignore_index=True)
    keys = ["slide", "seed", "method", "protocol"]
    if (
        len(scores) != len(expected)
        or set(scores[keys].itertuples(index=False, name=None)) != expected
        or not np.isfinite(scores[["macro", "ari", "nmi"]]).all().all()
        or scores[["emb_sha", "label_sha"]].isna().any().any()
        or not scores.groupby(keys[:3]).emb_sha.nunique().eq(1).all()
    ):
        raise ValueError(f"Incomplete or inconsistent whole-slide scores in {root}")
    return scores.rename(columns={"slide": "sample", "emb_sha": "embedding_hash"})


def whole_labels(root, row):
    path = root / row.source
    pred = np.load(path, allow_pickle=False)
    if pred.ndim != 1 or pred.dtype.kind not in "iu" or digest(pred) != row.label_sha:
        raise ValueError(f"Invalid label array at {path}")
    return pred


def main(run, data, archive, recovered, out):
    rd = run / "stable" / "readout"
    if (rd / "protocol.txt").read_text().strip() != "g5-strict":
        raise ValueError(rd)
    final = rd.parent / "final"
    primary = pd.read_table(final / "unified_26sections_all_methods_g5.tsv")
    ab = pd.read_table(final / "internal_scores.tsv")
    scores = pd.concat([primary, ab[ab.method.isin(["Edge_basis", "Fixed_graph"])]])
    ws = whole_scores(recovered)
    sources = {sample: path for sample, _, _, path in get_all_26_slices(data)}
    arrays, rows, stats, dots = {}, [], [], []
    for sample, head, methods in targets():
        whole = sample.endswith("_WS")
        tag = sample.lower()
        path = (
            data / "tier3_ext_xenium_breast" / (tag + ".h5ad")
            if whole
            else sources[sample]
        )
        a = ad.read_h5ad(path)
        xy = np.asarray(a.obsm["spatial"], float)
        domains, y = np.unique(
            a.obs.domain.astype(str).to_numpy(dtype=str), return_inverse=True
        )
        ids = np.asarray(a.obs_names, dtype=str)
        arrays[sample + "__y_true"] = y
        arrays[sample + "__coords"] = xy
        arrays[sample + "__domains"] = domains
        df = ws if whole else scores
        print(sample, head, len(y), len(domains), flush=True)
        for method in methods:
            sub = df[
                (df["sample"] == sample) & (df.protocol == head) & (df.method == method)
            ].sort_values(["macro", "seed"])
            if sorted(sub.seed) != (SEEDS[:3] if whole else SEEDS):
                raise ValueError((sample, head, method, sub.seed.tolist()))
            row = sub.iloc[len(sub) // 2]
            seed = int(row.seed)
            if whole:
                source = row.source
                pred = whole_labels(recovered, row)
            else:
                name = f"{sample}__{seed}"
                kind = group(method, rd, name)
                root = run if kind in ("internal", "ablations") else archive
                source = f"stable/readout/{kind}/{name}/labels.npz"
                with np.load(archive / "emb/internal" / (name + ".npz")) as z:
                    np.testing.assert_array_equal(z["xy"], xy)
                    np.testing.assert_array_equal(z["y"], y)
                    np.testing.assert_array_equal(z["ids"], ids)
                    if (
                        z["input_hash"].item() != row.input_hash
                        or z["seed"].item() != seed
                    ):
                        raise ValueError(name)
                with np.load(root / source) as bundle:
                    pred = bundle[method + "__" + head]
                raw = pd.read_table((root / source).with_name("scores.tsv"))
                raw = raw[(raw.method == method) & (raw.protocol == head)]
                if len(raw) != 1 or any(
                    raw.iloc[0][k] != row[k]
                    for k in [
                        "sample",
                        "seed",
                        "input_hash",
                        "embedding_hash",
                        "graph_hash",
                    ]
                ):
                    raise ValueError((sample, method, source))
            calc = score_partition(y, pred)
            np.testing.assert_allclose(
                [calc[k] for k in ("macro", "ari", "nmi", "n_clusters")]
                + [len(domains)],
                [row.macro, row.ari, row.nmi, row.k, row.k_true],
                rtol=0,
                atol=1e-12,
            )
            if head == "exact_leiden" and row.k != row.k_true:
                raise ValueError((sample, head, method))
            key = "__".join((sample, head, method))
            arrays[key] = pred
            rows.append(
                dict(
                    sample=sample,
                    protocol=head,
                    method=method,
                    seed=seed,
                    n=len(y),
                    k_true=len(domains),
                    k=row.k,
                    macro=row.macro,
                    ari=row.ari,
                    nmi=row.nmi,
                    mean_macro=sub.macro.mean(),
                    sd_macro=sub.macro.std(),
                    mean_ari=sub.ari.mean(),
                    seeds=len(sub),
                    source=source,
                    input_hash=row.get("input_hash", ""),
                    graph_hash=row.get("graph_hash", ""),
                    embedding_hash=row.get("embedding_hash", ""),
                    ids_sha256=digest(ids),
                    labels_sha256=digest(pred),
                    coords_sha256=digest(xy),
                    truth_sha256=digest(y),
                )
            )
            if method == "REALM" and sample in MARKERS:
                add_markers(a, sample, pred, domains, y, arrays, stats, dots)
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "partitions.npz", **arrays)
    summary = primary[
        ["sample", "cohort", "donor", "seed", "method", "protocol", "macro", "ari"]
    ]
    scan = pd.read_table(final / "structure_scan.tsv")
    scan = scan[
        [
            "sample",
            "donor",
            "seed",
            "method",
            "res",
            "island_iou",
            "split",
            "false_cut",
            "k",
        ]
    ]
    for name, frame in [
        ("manifest", pd.DataFrame(rows)),
        ("markers", pd.DataFrame(stats)),
        ("dots", pd.DataFrame(dots)),
        ("scores", summary),
        ("scan", scan),
    ]:
        frame.to_csv(out / (name + ".tsv"), sep="\t", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("run", "data", "archive", "recovered", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    main(**vars(parser.parse_args()))
