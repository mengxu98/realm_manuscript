from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import sparse

import check_environment
import prepare_g5_replay as prep
import run_extensions as exp
from region_recovery.reference import cellcharter
from graph_readout.run_gpu import get_all_26_slices
from prepare_g5_replay import INTERNAL
from summarize_g5_replay import METRICS, NC


def test_benchmark_configuration():
    root = Path(__file__).resolve().parents[2]
    cfg = yaml.safe_load((root / "data/configs/benchmark_protocol.yaml").read_text())
    assert cfg["evaluation_protocol"] == exp.g.G5_VERSION
    assert tuple(cfg["random_seeds"]) == exp.SEEDS
    replay = cfg["frozen_replay"]
    assert replay["sections"] == len(get_all_26_slices(Path(".")))
    assert tuple(replay["heads"]) == exp.g.HEADS
    assert replay["cohorts_for_ranking"] == NC
    assert replay["metrics"] == METRICS
    assert replay["seeds_per_section"] == len(exp.SEEDS)
    assert tuple(replay["whole_slide_seeds"]) == exp.SEEDS[:3]
    assert tuple(replay["update_budgets"]) == exp.BUDGETS
    assert replay["sensitivity_configurations"] == len(exp.configurations(3.1))
    assert (
        tuple(cfg["clustering_heads"]["primary_estimated_k"]["resolution_grid"])
        == exp.g.AUTO_GRID
    )
    assert cfg["graph_support"]["spatial"]["omega_default"] == "auto"
    assert cfg["clustering_heads"]["gmm_oracle_k"]["covariance_type"] == "diag"
    assert INTERNAL["Initial"] == {"max_iters": 1, "dual_readout": "none"}
    assert len(exp.configurations(3.1)) == 13
    assert exp.configurations(3.1)["lam_2.0x"] == {"lam": 6.2}
    assert exp.BUDGETS == (0, 1, 2, 3, 5, 7, 15, 30)
    assert len(get_all_26_slices(Path("."))) == 26


def test_require_frozen_realm_matches_defaults():
    assert check_environment.require_frozen_realm() == exp.realm.__version__


def test_held_out_markers_do_not_affect_input():
    counts = np.arange(120, dtype=float).reshape(20, 6) % 9
    data = ad.AnnData(sparse.csr_matrix(counts))
    data.var_names = ["MOBP", "PCP4", "a", "b", "c", "d"]
    data.layers["raw_counts"] = data.X.copy()
    features, targets = exp.marker_inputs(data, "brain")
    counts[:, :2] += 500
    data.layers["raw_counts"] = sparse.csr_matrix(counts)
    changed, other = exp.marker_inputs(data, "brain")
    assert features.shape == (20, 4)
    np.testing.assert_array_equal(features, changed)
    assert not np.array_equal(targets, other)
    with pytest.raises(ValueError, match="Missing markers"):
        exp.marker_inputs(data, "breast")


def test_spatial_folds_use_training_only():
    xy = np.indices((8, 8)).reshape(2, -1).T
    splits = exp.folds(xy)
    assert set(splits) == {"grid", "quadrants"}
    assert not np.array_equal(splits["grid"], splits["quadrants"])
    values = np.arange(128).reshape(64, 2)
    for ids in splits.values():
        np.testing.assert_array_equal(np.bincount(ids), np.full(4, 16))
        r2, stats = exp.predict_blocks(values, ids, ids)
        assert r2 == 0
        assert all(row["fallback"] == row["n_test"] == 16 for row in stats)
        pred = xy[:, 0] % 3
        r2, stats = exp.predict_blocks(values, pred, ids)
        for row in stats:
            test = ids == row["fold"]
            expected = np.array(
                [values[(~test) & (pred == j)].mean(0) for j in pred[test]]
            )
            assert row["sse"] == pytest.approx(np.sum((values[test] - expected) ** 2))
    with pytest.raises(ValueError, match="Empty spatial fold"):
        exp.predict_blocks(values, pred, np.zeros(64, dtype=int))


def test_partition_metrics_do_not_depend_on_label_ids():
    y = np.repeat(np.arange(3), 8)
    metrics = exp.classes(y, np.array([40, 9, 19])[y])
    assert metrics["k"] == 3
    for key in ["macro", "nmi", "ari"]:
        assert metrics[key] == pytest.approx(1)
    for key in ["merge", "split"]:
        assert metrics[key] == pytest.approx(0, abs=1e-12)


def test_whole_slide_heads_and_holdout(tmp_path):
    rng = np.random.default_rng(91)
    data = ad.AnnData(rng.normal(size=(136, 28)).astype("float32"))
    data.var["highly_variable"] = np.arange(28) < 24
    data.var["stavag_heldout"] = np.arange(28) >= 24
    data.obs["domain"] = np.repeat(np.arange(17), 8).astype(str)
    data.obsm["spatial"] = np.column_stack((np.arange(136) % 17, np.arange(136) // 17))
    exp.whole(data, tmp_path, "example", "REALM", 11)
    records = pd.read_table(tmp_path / "whole.tsv")
    assert tuple(records.protocol) == exp.g.HEADS
    assert records.emb_sha.nunique() == 1
    assert records.heldout_r2.notna().all()
    for row in records.itertuples():
        pred = np.load(tmp_path / (row.protocol + ".npy"))
        assert exp.digest(pred) == row.label_sha
        assert row.k == len(np.unique(pred))
        if row.protocol != "auto_leiden":
            assert row.k == 17
    data.var["stavag_heldout"] = True
    with pytest.raises(ValueError, match="held-out"):
        exp.whole(data, tmp_path, "example", "REALM", 11)


@pytest.fixture
def section():
    data = ad.AnnData(
        np.random.default_rng(4).normal(size=(170, 44)).astype(np.float32)
    )
    data.obsm["spatial"] = np.column_stack((np.arange(170) % 17, np.arange(170) // 17))
    data.obs["domain"] = np.repeat(np.arange(17), 10).astype(str)
    data.var["highly_variable"] = np.arange(44) < 40
    return data


def test_cache_requires_matching_input_seed_and_implementation(
    tmp_path, monkeypatch, section
):
    monkeypatch.setattr(prep, "SEEDS", (11,))
    args = SimpleNamespace(
        group="internal",
        out=tmp_path,
        implementation=check_environment.require_frozen_realm(),
    )
    (tmp_path / args.group).mkdir()
    path = tmp_path / "section.h5ad"
    section.write_h5ad(path)
    spec = ("section", "HER2st", "donor", path)
    prep.generate(spec, args)
    target = tmp_path / args.group / "section__11.npz"
    with np.load(target) as cache:
        saved = dict(cache)
    assert set(INTERNAL) <= saved.keys()
    prep.generate(spec, args)
    for key, value in [
        ("implementation", "older"),
        ("seed", 19),
        ("input_hash", "other"),
    ]:
        np.savez(target, **(saved | {key: value}))
        with pytest.raises(ValueError, match=target.name):
            prep.generate(spec, args)
    saved.pop("implementation")
    np.savez(target, **saved)
    with pytest.raises(ValueError, match=target.name):
        prep.generate(spec, args)


def test_independent_update_budgets_and_adaptive_default(tmp_path, section):
    exp.trajectory(section, tmp_path, dict(sample="section", seed=11))
    rounds = pd.read_table(tmp_path / "traj.tsv")
    history = pd.read_table(tmp_path / "traj_history.tsv")
    sensitivity = pd.read_table(tmp_path / "sens.tsv")
    assert tuple(rounds["round"]) == tuple(rounds.iterations) == exp.BUDGETS
    for r in exp.BUDGETS:
        assert list(history.loc[history["round"] == r, "iter"]) == list(range(r + 1))
    x, xy, _ = exp._extract_matrix(section)
    default = exp.fit(np.ascontiguousarray(x), xy, 11)
    assert set(sensitivity.cfg) == set(exp.configurations(default.lam_eff))
    assert sensitivity.set_index("cfg").loc["default", "emb_sha"] == exp.digest(
        default.embedding
    )
    with np.load(tmp_path / "traj.npz") as labels:
        for r, hashed in zip(rounds["round"], rounds.label_sha):
            assert exp.digest(labels[str(r)]) == hashed


def test_cellcharter_rejects_unverified_source(tmp_path, monkeypatch):
    wheel = tmp_path / "other.whl"
    wheel.write_bytes(b"different version")
    monkeypatch.setenv("CELLCHARTER_WHEEL", str(wheel))
    with pytest.raises(ValueError, match="checksum"):
        cellcharter()


@pytest.mark.parametrize("bad", [["True", "False"], [1, np.nan], [0, 2], [True, pd.NA]])
def test_invalid_feature_mask(bad):
    data = SimpleNamespace(var=pd.DataFrame({"highly_variable": bad}))
    with pytest.raises(ValueError, match="highly_variable"):
        check_environment.feature_mask(data)
    data.var["stavag_heldout"] = bad
    with pytest.raises(ValueError, match="stavag_heldout"):
        check_environment.feature_mask(data, "stavag_heldout")


def test_whole_export_layouts(tmp_path):
    import export_partition_panels as panels

    table = (
        Path(__file__).resolve().parents[2]
        / "results/unified_g5/part2_wholeslide_xenium_g5.tsv"
    )
    scores = pd.read_table(table)
    labels = np.arange(8, dtype=np.int32)
    scores["label_sha"] = exp.digest(labels)
    for (sample, seed, method), part in scores.groupby(["slide", "seed", "method"]):
        folder = tmp_path / f"{sample}__{seed}" / method
        folder.mkdir(parents=True)
        part.to_csv(folder / "whole.tsv", sep="\t", index=False)
    current = panels.whole_scores(tmp_path)
    assert len(current) == 192
    row = current.iloc[0]
    np.save(tmp_path / row.source, labels)
    np.testing.assert_array_equal(panels.whole_labels(tmp_path, row), labels)
    np.save(tmp_path / row.source, labels[::-1])
    with pytest.raises(ValueError, match="label array"):
        panels.whole_labels(tmp_path, row)
    (tmp_path / "audit").mkdir()
    archive = tmp_path / "audit/ws_scores.tsv"
    scores.to_csv(archive, sep="\t", index=False)
    with pytest.raises(ValueError, match="Mixed"):
        panels.whole_scores(tmp_path)
    archive.unlink()
    part.iloc[1:].to_csv(folder / "whole.tsv", sep="\t", index=False)
    with pytest.raises(ValueError, match="Incomplete"):
        panels.whole_scores(tmp_path)
    part.assign(seed=99).to_csv(folder / "whole.tsv", sep="\t", index=False)
    with pytest.raises(ValueError, match="identity"):
        panels.whole_scores(tmp_path)
    old = tmp_path / "archive"
    (old / "audit").mkdir(parents=True)
    scores.to_csv(old / "audit/ws_scores.tsv", sep="\t", index=False)
    restored = panels.whole_scores(old)
    keys = ["sample", "seed", "method", "protocol"]
    for frame in (current, restored):
        frame.set_index(keys, inplace=True)
    pd.testing.assert_frame_equal(
        current.drop(columns="source").sort_index(),
        restored.drop(columns="source").sort_index(),
    )


def test_ablation_paths(tmp_path):
    from export_partition_panels import group

    name = "her2st_G2__11"
    for method in ("Fixed_graph", "Edge_basis"):
        assert group(method, tmp_path, name) == "internal"
    (tmp_path / "ablations" / name).mkdir(parents=True)
    for method in ("Fixed_graph", "Edge_basis"):
        assert group(method, tmp_path, name) == "ablations"
    assert group("REALM", tmp_path, name) == "internal"
    assert group("GraphPCA", tmp_path, name) == "external"
