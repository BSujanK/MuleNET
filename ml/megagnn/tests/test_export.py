import importlib.util
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

# MegaGNN/__init__.py imports torch and PyG, so load the module by path.
_PATH = Path(__file__).resolve().parents[1] / "MegaGNN" / "mulenet.py"
_spec = importlib.util.spec_from_file_location("mulenet", _PATH)
mn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mn)

META = {
    "model": "mega_pna", "seed": 7, "config_sha256": "ab", "code_version": "unknown",
    "gpu_name": "T4", "torch_version": "2.2.2", "target_epochs": 400,
}
METRIC_KEYS = {
    "model", "seed", "config_sha256", "code_version", "best_epoch", "epochs_run",
    "val_f1", "test_f1", "test_precision", "test_recall", "test_pr_auc",
    "train_seconds", "gpu_name", "torch_version", "stopped_reason", "target_epochs",
}


def collectors(val, test):
    out = {}
    for name, (ids, prob, label) in (("val", val), ("test", test)):
        out[name] = mn.ScoreCollector()
        out[name].add(ids, prob, label)
    return out


def perf(f1):
    return {"f1": f1, "precision": 0.5, "recall": 0.25, "pr-auc": 0.3}


VAL = ([10, 11, 12, 13], [0.9, 0.2, 0.7, 0.4], [1, 0, 0, 1])
TEST = ([20, 21, 22], [0.8, 0.6, 0.1], [1, 0, 1])


def test_f1_uses_a_strict_threshold_and_zero_when_nothing_is_predicted():
    prob, label = [0.9, 0.5, 0.2, 0.7], [1, 1, 0, 0]
    assert mn.f1_binary(prob, label, 0.5) == pytest.approx(0.5)
    assert mn.f1_binary([0.1, 0.2], [1, 0], 0.5) == 0.0


def test_scores_frame_has_the_export_columns_and_dtypes_and_each_edge_once(tmp_path):
    frame = mn.scores_frame(collectors(VAL, TEST))
    path = tmp_path / "edge_scores.parquet"
    mn.write_scores(frame, str(path))
    table = pq.read_table(path)
    assert [(f.name, str(f.type)) for f in table.schema] == [
        ("edge_id", "int64"), ("split", "string"), ("prob", "float"), ("label", "int8")]
    assert table.num_rows == 7
    assert sorted(set(table.column("split").to_pylist())) == ["test", "val"]
    assert len(set(table.column("edge_id").to_pylist())) == 7
    assert not list(tmp_path.glob("*.tmp"))


def test_collector_rejects_misaligned_or_non_binary_batches():
    c = mn.ScoreCollector()
    with pytest.raises(ValueError, match="edge ids"):
        c.add([1, 2], [0.1], [0, 1])
    with pytest.raises(ValueError, match="binary"):
        c.add([1, 2], [0.1, 0.2], [0, 2])


def test_check_scores_passes_when_f1_matches_and_logs_export_mismatch_otherwise(caplog):
    frame = mn.scores_frame(collectors(VAL, TEST))
    val_f1 = round(mn.f1_binary(VAL[1], VAL[2], 0.5), 4)
    test_f1 = round(mn.f1_binary(TEST[1], TEST[2], 0.5), 4)
    with caplog.at_level(logging.ERROR):
        assert mn.check_scores(frame, {"val": val_f1, "test": test_f1}, 0.5, 4)
    assert "EXPORT_MISMATCH" not in caplog.text
    with caplog.at_level(logging.ERROR):
        assert not mn.check_scores(frame, {"val": val_f1, "test": test_f1 + 0.01}, 0.5, 4)
    assert "EXPORT_MISMATCH split=test" in caplog.text


def test_check_coverage_flags_missing_and_duplicated_edges(caplog):
    frame = mn.scores_frame(collectors(VAL, TEST))
    assert mn.check_coverage(frame, {"val": 4, "test": 3})
    with caplog.at_level(logging.ERROR):
        assert not mn.check_coverage(frame, {"val": 5, "test": 3})
    assert "EXPORT_COVERAGE split=val rows=4 unique=4 expected=5" in caplog.text
    dup = mn.scores_frame(collectors(VAL, ([20, 20, 22], TEST[1], TEST[2])))
    assert not mn.check_coverage(dup, {"val": 4, "test": 3})


def test_export_is_rewritten_only_on_a_strictly_better_val_f1(tmp_path):
    export = mn.RunExport(str(tmp_path), META, {"val": 4, "test": 3}, 0.5, 4)
    scores = tmp_path / "edge_scores.parquet"
    assert export.update(3, perf(0.40), perf(0.30), collectors(VAL, TEST), 4, 10.0)
    first = scores.read_bytes()
    other = collectors(([10, 11, 12, 13], [0.1] * 4, [1, 0, 0, 1]), TEST)
    assert not export.update(7, perf(0.40), perf(0.35), other, 8, 20.0)
    assert not export.update(11, perf(0.39), perf(0.35), other, 12, 30.0)
    assert scores.read_bytes() == first
    assert export.update(15, perf(0.45), perf(0.35), other, 16, 40.0)
    assert scores.read_bytes() != first
    assert export.best["epoch"] == 15


def test_run_metrics_has_the_contract_keys_and_the_stop_reason(tmp_path):
    export = mn.RunExport(str(tmp_path), META, {"val": 4, "test": 3}, 0.5, 4)
    export.update(3, perf(0.4), perf(0.3), collectors(VAL, TEST), 4, 10.0)
    metrics = json.loads((tmp_path / "run_metrics.json").read_text())
    assert set(metrics) == METRIC_KEYS
    assert metrics["stopped_reason"] == mn.IN_PROGRESS
    assert (metrics["best_epoch"], metrics["epochs_run"], metrics["val_f1"],
            metrics["test_f1"], metrics["target_epochs"]) == (3, 4, 0.4, 0.3, 400)
    export.write_metrics(12, 99.5, "wall_clock")
    metrics = json.loads((tmp_path / "run_metrics.json").read_text())
    assert (metrics["stopped_reason"], metrics["epochs_run"], metrics["best_epoch"],
            metrics["train_seconds"]) == ("wall_clock", 12, 3, 99.5)


def test_best_state_carried_into_a_new_exporter_is_not_overwritten_by_a_worse_epoch(tmp_path):
    first = mn.RunExport(str(tmp_path), META, {"val": 4, "test": 3}, 0.5, 4)
    first.update(3, perf(0.5), perf(0.4), collectors(VAL, TEST), 4, 10.0)
    before = (tmp_path / "edge_scores.parquet").read_bytes()
    resumed = mn.RunExport(str(tmp_path), META, {"val": 4, "test": 3}, 0.5, 4,
                           best=dict(first.best))
    worse = collectors(([10, 11, 12, 13], [0.1] * 4, [1, 0, 0, 1]), TEST)
    assert not resumed.update(7, perf(0.45), perf(0.4), worse, 8, 20.0)
    assert (tmp_path / "edge_scores.parquet").read_bytes() == before
    assert resumed.best["epoch"] == 3


def test_model_name_follows_the_config():
    assert mn.model_name("Small-HI", True, True) == "mega_pna"
    assert mn.model_name("Small-HI", False, True) == "multi_pna_eu"
    with pytest.raises(ValueError):
        mn.model_name("Small-HI", False, False)
    with pytest.raises(ValueError):
        mn.model_name("Small-LI", True, True)


def test_config_hash_ignores_run_specific_keys_but_not_model_settings():
    base = {"seed": 1, "out_dir": "/a", "dataset": {"dir": "/d", "name": "Small-HI"},
            "train": {"resume_from": "", "eval_period": 4}, "wandb": {"use": False},
            "optim": {"base_lr": 0.0008}}
    other = {"seed": 2, "out_dir": "/b", "dataset": {"dir": "/e", "name": "Small-HI"},
             "train": {"resume_from": "/x", "eval_period": 4}, "wandb": {"use": True},
             "optim": {"base_lr": 0.0008}}
    changed = {**base, "optim": {"base_lr": 0.001}}
    assert mn.config_sha256(base) == mn.config_sha256(other)
    assert mn.config_sha256(base) != mn.config_sha256(changed)
    assert base["seed"] == 1


def test_edge_map_is_the_identity_on_raw_rows_and_rejects_a_renumbering():
    frame = mn.edge_map_frame([2, 0, 3, 1])
    assert frame["edge_id"].tolist() == [0, 1, 2, 3]
    assert frame["raw_row"].tolist() == [0, 1, 2, 3]
    assert frame.dtypes.astype(str).tolist() == ["int64", "int64"]
    with pytest.raises(ValueError, match="permutation"):
        mn.edge_map_frame([0, 2, 3])


def test_split_ids_cover_every_edge_once():
    edge_ids = np.array([5, 3, 9, 1, 7])
    frame = mn.split_ids_frame(edge_ids, {"train": [0, 1], "val": [2], "test": [3, 4]})
    assert frame["edge_id"].tolist() == [1, 3, 5, 7, 9]
    assert frame["split"].tolist() == ["test", "train", "train", "test", "val"]
    with pytest.raises(ValueError, match="overlaps"):
        mn.split_ids_frame(edge_ids, {"train": [0, 1], "val": [1, 2], "test": [3, 4]})
    with pytest.raises(ValueError, match="no split"):
        mn.split_ids_frame(edge_ids, {"train": [0, 1], "val": [2], "test": [3]})


def test_label_column_follows_each_edge_through_the_export():
    raw = pd.Series([0, 1, 1, 0, 1], index=[40, 41, 42, 43, 44], name="raw")
    val_ids, test_ids = np.array([43, 40, 42]), np.array([44, 41])
    frame = mn.scores_frame(collectors(
        (val_ids, [0.1, 0.2, 0.9], raw.loc[val_ids].to_numpy()),
        (test_ids, [0.8, 0.3], raw.loc[test_ids].to_numpy())))
    joined = frame.join(raw, on="edge_id")
    assert (joined["label"] == joined["raw"]).all()
    assert frame["label"].dtype == np.int8
