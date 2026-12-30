import argparse
import hashlib
import json
from functools import lru_cache
from tempfile import TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import anndata as ad
import igraph as ig
import numpy as np
import pandas as pd
import scanpy as sc

from g5_protocol import (
    HEADS,
    SCAN_GRID,
    G5_VERSION,
    fuzzy_graph,
    partition,
    predict,
    csr_to_igraph,
)
from prepare_g5_replay import ABLATIONS, CORE, CORE_ONLY, INTERNAL
from run_unified_g5 import _partition_metrics, _spatial_adj

EXTERNAL = ("GraphPCA", "BANKSY_0.2", "BANKSY_0.8", "PCA", "CellCharter", "Tessera")
GPU = ("STAGATE", "GraphST", "SEDR")


def previous_external_graph(z, seed):
    from sklearn.neighbors import NearestNeighbors
    from umap.umap_ import fuzzy_simplicial_set

    z = np.asarray(z, dtype=np.float64)
    k = min(15, len(z) - 1)
    d, idx = (
        NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(z).kneighbors(z)
    )
    w, _, _ = fuzzy_simplicial_set(
        z,
        n_neighbors=k,
        random_state=np.random.RandomState(seed),
        metric="euclidean",
        knn_indices=idx,
        knn_dists=d,
    )
    w = (0.5 * (w + w.T)).tocsr()
    w.eliminate_zeros()
    return csr_to_igraph(w)


def legacy_graph(z, seed):
    a = ad.AnnData(X=np.asarray(z, dtype=np.float32))
    sc.pp.neighbors(
        a,
        n_neighbors=min(15, len(z) - 1),
        use_rep="X",
        metric="euclidean",
        random_state=seed,
    )
    conn = a.obsp["connectivities"].tocsr()
    coo = (0.5 * (conn + conn.T)).tocoo()
    keep = coo.row < coo.col
    graph = ig.Graph(
        n=len(z),
        edges=list(zip(coo.row[keep].tolist(), coo.col[keep].tolist())),
        directed=False,
    )
    graph.es["weight"] = coo.data[keep].astype(float).tolist()
    return graph


def digest(g):
    h = hashlib.sha256()
    h.update(np.asarray(g.get_edgelist(), dtype="<i8").tobytes())
    h.update(np.asarray(g.es["weight"], dtype="<f8").tobytes())
    return h.hexdigest()


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


@lru_cache(maxsize=1)
def readout_sources():
    return {
        name: checksum(Path(__file__).with_name(name))
        for name in (
            "replay_g5.py",
            "g5_protocol.py",
            "run_unified_g5.py",
            "prepare_g5_replay.py",
        )
    }


def process(path, out, group, previous=False, manual=False):
    dest = out / group / path.stem
    inputs = [path]
    if group in GPU:
        inputs.append(path.parent.parent / group / path.name)
    identity = dict(
        group=group,
        sample=path.stem,
        protocol="previous" if previous else "manual" if manual else G5_VERSION,
        sources=readout_sources(),
        inputs=[checksum(item) for item in inputs],
    )
    if dest.exists():
        error = f"Incomplete or stale replay at {dest}. Use a fresh output directory."
        try:
            saved = json.loads((dest / "receipt.json").read_text())
            files = ["scores.tsv", "labels.npz"]
            if (dest / "scan.tsv").exists():
                files.append("scan.tsv")
            if saved != dict(identity, outputs={f: checksum(dest / f) for f in files}):
                raise ValueError(error)
        except (OSError, json.JSONDecodeError, UnicodeError) as exc:
            raise ValueError(error) from exc
        return path.stem, "verified", "cached"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".pending-") as folder:
        work = Path(folder)
        result = compute(path, work, group, previous, manual)
        outputs = {f.name: checksum(f) for f in work.iterdir()}
        (work / "receipt.json").write_text(
            json.dumps(dict(identity, outputs=outputs), sort_keys=True) + "\n"
        )
        work.rename(dest)
        return result


def compute(path, dest, group, previous, manual):
    with np.load(path) as data:
        keys = ("sample", "cohort", "donor", "seed", "input_hash")
        info = {k: data[k].item() for k in keys}
        x, y, seed, cohort = data["xy"], data["y"], info["seed"], info["cohort"]
        adj = _spatial_adj(x)
        k = len(np.unique(y))
        if group in GPU:
            methods = (group,)
        elif group == "external":
            methods = EXTERNAL
        elif group == "ablations":
            methods = tuple(ABLATIONS) + (tuple(CORE_ONLY) if cohort in CORE else ())
        else:
            methods = tuple(INTERNAL)
        records, scan, labels = [], [], {}
        for method in methods:
            if method in GPU:
                with np.load(path.parent.parent / method / path.name) as cached:
                    if cached["method"].item() != method or any(
                        cached[key].item() != info[key] for key in keys
                    ):
                        raise ValueError(f"GPU input mismatch for {path.name} {method}")
                    z = cached["embedding"]
            else:
                z = data[method]
            index = data["tile_index"] if method == "Tessera" else np.arange(len(y))
            if len(index) != len(y) or not np.array_equal(
                np.unique(index), np.arange(len(z))
            ):
                raise ValueError((path, method))
            graph = (
                legacy_graph(z, seed)
                if group in ("internal", "ablations") and previous
                else previous_external_graph(z, seed)
                if previous or manual
                else fuzzy_graph(z, seed=seed)
            )
            row = dict(
                **info,
                method=method,
                nodes=len(z),
                edges=graph.ecount(),
                graph_hash=digest(graph),
                embedding_hash=hashlib.sha256(z.tobytes()).hexdigest(),
            )
            if method == "REALM":
                row.update({m: data[m].item() for m in ("omega", "lam", "energy")})
            parts = None
            if cohort in {"DLPFC_noncal", "HER2st"} and method in (
                "REALM",
                "Initial",
                *EXTERNAL,
            ):
                parts = {r: partition(graph, r, seed) for r in SCAN_GRID}
                for res, pred in parts.items():
                    cells = pred[index]
                    labels[f"{method}__scan_{res}"] = cells
                    scan.append(
                        dict(
                            **info,
                            method=method,
                            res=res,
                            **_partition_metrics(y, cells, adj),
                        )
                    )
            for head in HEADS:
                pred, raw, res, sil, post = predict(z, graph, head, seed, k, parts)
                cells = pred[index]
                if head == "exact_leiden" and len(np.unique(cells)) != min(k, len(z)):
                    raise ValueError((path, method, head))
                if parts is not None and head == "auto_leiden":
                    np.testing.assert_array_equal(
                        cells, labels[f"{method}__scan_{res}"]
                    )
                labels[f"{method}__{head}"] = cells
                met = _partition_metrics(y, cells, adj)
                records.append(
                    dict(
                        **row,
                        protocol=head,
                        raw_k=raw,
                        res=res,
                        sil=sil,
                        post=post,
                        n_clusters=met["k"],
                        **met,
                    )
                )
        np.savez_compressed(dest / "labels.npz", **labels)
        if scan:
            pd.DataFrame(scan).to_csv(dest / "scan.tsv", sep="\t", index=False)
        pd.DataFrame(records).to_csv(dest / "scores.tsv", sep="\t", index=False)
        return path.stem, len(records), len(scan)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--emb", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--group",
        choices=("internal", "external", "ablations", *GPU),
        required=True,
    )
    p.add_argument("--workers", type=int, default=4)
    variant = p.add_mutually_exclusive_group()
    variant.add_argument("--previous", action="store_true")
    variant.add_argument("--manual", action="store_true")
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    base = args.emb / ("internal" if args.group in GPU else args.group)
    if args.partial and args.group not in GPU:
        p.error("Partial evaluation applies only to exported GPU embeddings")
    if args.manual and args.group not in ("internal", "ablations"):
        p.error("The original manual rule only needs an additional internal run")
    args.out.mkdir(parents=True, exist_ok=True)
    marker = args.out / "protocol.txt"
    expected = "previous" if args.previous else "manual" if args.manual else G5_VERSION
    if marker.exists() and marker.read_text().strip() != expected:
        raise ValueError("Use distinct output directories for different protocols")
    if not marker.exists():
        marker.write_text(expected + "\n")

    sources = sorted(
        path
        for path in base.glob("*__*.npz")
        if not path.name.endswith((".part.npz", ".partial.npz"))
    )
    if len(sources) != 130:
        raise ValueError((base, len(sources)))
    if args.partial:
        sources = [p for p in sources if (args.emb / args.group / p.name).exists()]
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [
            pool.submit(process, path, args.out, args.group, args.previous, args.manual)
            for path in sources
        ]
        for job in as_completed(jobs):
            print(args.group, *job.result(), flush=True)


if __name__ == "__main__":
    main()
