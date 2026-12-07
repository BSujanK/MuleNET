import json
import shutil
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contract import validate_artifacts  # noqa: E402

FIXTURES = Path(__file__).resolve().parents[3] / "artifacts" / "fixtures"


@pytest.fixture
def art(tmp_path):
    dest = tmp_path / "art"
    shutil.copytree(FIXTURES, dest)
    return dest


def rewrite(art, name, fn):
    path = art / f"{name}.parquet"
    pq.write_table(fn(pq.read_table(path)), path)


def set_column(table, name, values):
    idx = table.schema.get_field_index(name)
    nullable = table.schema.field(idx).nullable or values.null_count > 0
    return table.set_column(idx, pa.field(name, values.type, nullable=nullable), values)


def test_fixtures_validate_cleanly():
    assert validate_artifacts(FIXTURES) == []


def test_missing_file_is_reported(art):
    (art / "rings.parquet").unlink()
    assert "rings.parquet: file is missing" in validate_artifacts(art)


def test_missing_column_is_reported(art):
    rewrite(art, "scores", lambda t: t.drop_columns(["prob"]))
    assert "scores.parquet: missing column 'prob'" in validate_artifacts(art)


def test_extra_column_is_reported(art):
    rewrite(art, "patterns", lambda t: t.append_column("note", pa.nulls(len(t), pa.string())))
    assert "patterns.parquet: unexpected column 'note'" in validate_artifacts(art)


def test_wrong_type_is_reported(art):
    rewrite(art, "transactions", lambda t: set_column(t, "ts", pc.cast(t["ts"], pa.int32())))
    errors = validate_artifacts(art)
    assert "transactions.parquet: column 'ts' has type int32, expected int64" in errors


def test_null_in_non_nullable_column_is_reported(art):
    rewrite(art, "scores", lambda t: set_column(t, "prob", pa.array([None] + t["prob"].to_pylist()[1:], pa.float32())))
    assert any("'prob' contains nulls" in e for e in validate_artifacts(art))


@pytest.mark.parametrize("name", ["scores", "ring_edges", "patterns"])
def test_dangling_edge_id_is_reported(art, name):
    rewrite(art, name, lambda t: set_column(t, "edge_id", pa.array([10**9] + t["edge_id"].to_pylist()[1:], pa.int64())))
    errors = validate_artifacts(art)
    assert any(e.startswith(f"{name}.parquet: 1 edge_id values not in transactions") for e in errors)


def test_overlapping_splits_are_reported(art):
    def duplicate_first_train_row_as_val(t):
        row = t.filter(pc.equal(t["split"], "train")).slice(0, 1)
        row = set_column(row, "split", pa.array(["val"]))
        return pa.concat_tables([t, row])

    rewrite(art, "transactions", duplicate_first_train_row_as_val)
    errors = validate_artifacts(art)
    assert any("train and val splits overlap on 1 edge_ids" in e for e in errors)


def test_out_of_order_timestamps_are_reported(art):
    def push_one_train_row_past_test(t):
        late = pc.max(t["ts"]).as_py() + 1
        idx = pc.index(t["split"], "train").as_py()
        ts = t["ts"].to_pylist()
        ts[idx] = late
        return set_column(t, "ts", pa.array(ts, pa.int64()))

    rewrite(art, "transactions", push_one_train_row_past_test)
    errors = validate_artifacts(art)
    assert any("timestamps out of order: train max ts" in e for e in errors)


def test_ring_edge_outside_test_window_is_reported(art):
    train_edge = pc.index(pq.read_table(art / "transactions.parquet")["split"], "train").as_py()
    rewrite(art, "ring_edges", lambda t: set_column(t, "edge_id", pa.array([train_edge] + t["edge_id"].to_pylist()[1:], pa.int64())))
    assert "ring_edges.parquet: 1 edges are outside the test split" in validate_artifacts(art)


def edit_metrics(art, fn):
    path = art / "metrics.json"
    metrics = json.loads(path.read_text(encoding="utf-8"))
    fn(metrics)
    path.write_text(json.dumps(metrics), encoding="utf-8")


def test_metrics_missing_key_is_reported(art):
    edit_metrics(art, lambda m: m["models"]["mega_pna"].pop("f1_std"))
    assert "metrics.json: 'models.mega_pna' is missing key 'f1_std'" in validate_artifacts(art)


def test_metrics_threshold_source_must_be_val(art):
    edit_metrics(art, lambda m: m["models"]["mega_pna"].update(threshold_source="test"))
    assert "metrics.json: 'models.mega_pna.threshold_source' must be 'val'" in validate_artifacts(art)


def test_metrics_missing_published_block_is_reported(art):
    edit_metrics(art, lambda m: m.pop("published"))
    assert "metrics.json: 'published' must be a non-empty object" in validate_artifacts(art)
