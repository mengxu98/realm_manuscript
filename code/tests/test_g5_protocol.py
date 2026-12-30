from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from umap.umap_ import smooth_knn_dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import g5_protocol as g5
from graph_readout import run_gpu
from replay_g5 import process
from run_unified_g5 import evaluate_embedding_all_heads
from summarize_g5_replay import holm, validate_keys
from tessera_comparison.run_tessera_benchmark import build_graphs_g1_g5


def example():
    y = np.repeat(np.arange(4), 19)
    z = np.random.default_rng(7).normal(size=(len(y), 18))
    z[:, 0] += y * 4
    return z, y


def test_neighbors_with_duplicates():
    z, _ = example()
    z[:30] = z[0]
    d, ids = g5.neighbors(z)
    assert d.shape == ids.shape == (len(z), 16)
    np.testing.assert_array_equal(ids[:, 0], np.arange(len(z)))
    np.testing.assert_array_equal(d[:, 0], np.zeros(len(z)))
    assert all(len(np.unique(row)) == 16 for row in ids)
    np.testing.assert_allclose(
        d, np.linalg.norm(z[:, None, :] - z[ids], axis=-1), atol=1e-6
    )
    assert np.all(np.diff(d, axis=1) >= 0)
    assert g5.fuzzy_graph(z).is_simple()


def test_unsafe_input():
    with pytest.raises(ValueError):
        g5.fuzzy_graph(np.array([[0], [np.nan]]))
    with pytest.raises(ValueError):
        g5.fuzzy_graph(np.empty((0, 3)))


@pytest.mark.parametrize("n", [1, 2, 9, 16, 76])
def test_identical_graphs(n):
    z = example()[0][:n]
    base = g5.fuzzy_graph(z)
    assert base.vcount() == n and base.is_simple() and not base.is_directed()
    if n < 3:
        assert base.ecount() == n - 1
    assert g5.neighbors(z)[0].shape[1] == min(16, n)
    for builder in (run_gpu.build_graphs_from_embedding, build_graphs_g1_g5):
        graph = builder(z)["G5_umap_fuzzy"]
        assert graph.get_edgelist() == base.get_edgelist()
        np.testing.assert_array_equal(graph.es["weight"], base.es["weight"])
        weights = np.asarray(graph.es["weight"])
        assert (weights > 0).all() and (weights <= 1.000001).all()


@pytest.mark.parametrize("scale", [0.01, 1, 1000])
def test_bandwidth_reference(scale):
    z = scale * example()[0]
    d, _ = g5.neighbors(z)
    pure = getattr(smooth_knn_dist, "py_func", smooth_knn_dist)
    ref = pure(d.astype(np.float32), 15.0)
    got = g5.bandwidths(d)
    assert np.isfinite(got).all()
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)
    assert np.min(g5.fuzzy_graph(z).es["weight"]) < 0.9


def test_identical_heads_and_scores():
    z, y = example()
    graph = g5.fuzzy_graph(z)
    parts = {r: g5.partition(graph, r, 19) for r in g5.SCAN_GRID}
    internal = evaluate_embedding_all_heads(
        z, y, None, "s", "c", "d", 19, "REALM", g5.HEADS
    )
    external = run_gpu._eval_one_seed("s", "c", "d", 19, "GraphST", z, y, 4, 0)
    external = {
        r["protocol"]: r for r in external if r["graph"] in ("G5_umap_fuzzy", "none")
    }
    modes = ("leiden_estimated_k", "leiden_exact_k", *g5.HEADS[2:])
    for row, mode in zip(internal, modes):
        head = row["protocol"]
        pred, raw, res, sil, post = g5.predict(z, graph, head, 19, 4, parts)
        other, meta = g5.named_head(z, graph, mode, 4, 19)
        np.testing.assert_array_equal(pred, other)
        assert (raw, post) == (meta["raw_k"], meta["post_action"])
        if head == "auto_leiden":
            np.testing.assert_array_equal(pred, parts[res])
        for field in ("macro", "ari", "nmi", "res", "n_clusters", "raw_k", "sil"):
            np.testing.assert_allclose(
                row[field], external[head][field], rtol=0, atol=1e-12
            )


def test_auto_tie_and_exact_repairs(monkeypatch):
    z, y = example()
    graph = g5.fuzzy_graph(z)
    labels, res, _ = g5.leiden_auto_unified(
        graph, z, 41, partitions={r: y for r in g5.AUTO_GRID}
    )
    assert res == min(g5.AUTO_GRID)
    np.testing.assert_array_equal(labels, y)
    monkeypatch.setattr(g5, "partition", lambda *args: y.copy())
    for k, expected in [(2, "ward_centroid_merge"), (4, "none"), (6, "kmeans_split")]:
        labels, action, _, raw = g5.leiden_exact_unified(graph, z, k, 19)
        assert (len(set(labels)), action, raw) == (k, expected, 4)


def test_replay_rejects_foreign_inputs(tmp_path):
    z, y = example()
    for group in ["internal", "SEDR"]:
        (tmp_path / group).mkdir()
    meta = dict(sample="s", donor="d", cohort="c", seed=11)
    src = tmp_path / "internal/s__11.npz"
    np.savez(src, xy=z[:, :2], y=y, input_hash="a", **meta)
    np.savez(
        tmp_path / "SEDR" / src.name, method="SEDR", input_hash="b", embedding=z, **meta
    )
    with pytest.raises(ValueError, match="input mismatch"):
        process(src, tmp_path / "out", "SEDR")


def test_summary_integrity():
    ref = pd.DataFrame(
        [
            dict(
                sample="s",
                donor="d",
                cohort="c",
                seed=11,
                method="m",
                protocol="auto_leiden",
                macro=0.3,
                ari=0.2,
                nmi=0.4,
            )
        ]
    )
    validate_keys(ref, ref)
    for bad in (
        pd.concat([ref, ref]),
        ref.assign(sample="other"),
        ref.assign(ari=np.nan),
    ):
        with pytest.raises(ValueError):
            validate_keys(bad, ref)
    np.testing.assert_allclose(
        holm(np.array([0.3, 0.001, 0.025, 0.3])), [0.6, 0.004, 0.075, 0.6]
    )


def test_replay_receipt(tmp_path):
    z, y = example()
    src = tmp_path / "internal/s__11.npz"
    src.parent.mkdir()
    meta = dict(sample="s", donor="d", cohort="c", seed=11, input_hash="a")
    np.savez(src, xy=z[:, :2], y=y, **meta)
    gpu = tmp_path / "SEDR" / src.name
    gpu.parent.mkdir()
    np.savez(gpu, method="SEDR", embedding=z, **meta)
    out = tmp_path / "out"
    dest = out / "SEDR" / src.stem
    assert process(src, out, "SEDR")[1:] == (4, 0)
    assert process(src, out, "SEDR")[-1] == "cached"
    with pytest.raises(ValueError, match="stale"):
        process(src, out, "SEDR", previous=True)
    for file in (
        src,
        gpu,
        dest / "labels.npz",
        dest / "scores.tsv",
        dest / "receipt.json",
    ):
        saved = file.read_bytes()
        file.write_bytes(b"")
        with pytest.raises(ValueError, match="stale"):
            process(src, out, "SEDR")
        file.write_bytes(saved)
    (dest / "scan.tsv").write_bytes(b"")
    with pytest.raises(ValueError, match="stale"):
        process(src, out, "SEDR")
    (dest / "scan.tsv").unlink()
    (dest / "labels.npz").unlink()
    with pytest.raises(ValueError, match="stale"):
        process(src, out, "SEDR")


def test_replay_requires_scan_when_generated(tmp_path, monkeypatch):
    import replay_g5

    z, y = example()
    monkeypatch.setattr(replay_g5, "INTERNAL", {"Initial": {}})
    src = tmp_path / "s__11.npz"
    np.savez(
        src,
        xy=z[:, :2],
        y=y,
        Initial=z,
        sample="s",
        donor="d",
        cohort="HER2st",
        seed=11,
        input_hash="a",
    )
    out = tmp_path / "out"
    assert process(src, out, "internal")[2] == len(g5.SCAN_GRID)
    assert process(src, out, "internal")[-1] == "cached"
    (out / "internal" / src.stem / "scan.tsv").unlink()
    with pytest.raises(ValueError, match="stale"):
        process(src, out, "internal")
