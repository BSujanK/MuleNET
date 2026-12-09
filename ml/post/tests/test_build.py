"""Exercise the post-processing CLI against small trainer exports."""

from __future__ import annotations

import csv
import json
import shutil
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ml.post.contract import SCHEMAS, validate_artifacts

ROOT = Path(__file__).resolve().parents[3]
MODELS = ("mega_pna", "multi_pna_eu")
WINDOW_SIZE = 102


def _tx(day: int, src: str, dst: str, label: int = 0, paid: str = "10.00",
        currency: str = "US Dollar") -> list:
    return [f"2022/09/{day:02} 00:00", "001", src, "001", dst, "11.00", currency,
            paid, currency, "ACH", label]


def _write_metrics(folder: Path, model: str, seed: int, val_f1: float, **extra) -> None:
    entry = {
        "model": model, "seed": seed, "config_sha256": "fixture", "code_version": "fixture",
        "best_epoch": 1, "epochs_run": 2, "target_epochs": 2, "val_f1": val_f1,
        "test_f1": 2 / 3, "test_precision": .5, "test_recall": 1., "test_pr_auc": .7,
        "train_seconds": 0, "gpu_name": "fixture", "torch_version": "fixture",
        "stopped_reason": "max_epoch", **extra,
    }
    (folder / "run_metrics.json").write_text(json.dumps(entry), encoding="utf-8")


@pytest.fixture
def corpus(tmp_path):
    paths = {name: tmp_path / filename for name, filename in (
        ("runs", "runs"), ("raw", "transactions.csv"), ("patterns", "patterns.txt"),
        ("cache", "cache"), ("out", "artifacts"),
    )}
    train = [_tx(1, "train_from", "train_to", 1, paid="20.00")]
    train += [_tx(1, "train_from", "train_to", 1)] * (WINDOW_SIZE - 1)
    val = [_tx(2, "val_from", "val_to", label) for label in [1, 0, 1] + [0] * 99]
    main = [_tx(3, "00a", "00b", 1, paid="001.00"), _tx(3, "00b", "00c"), _tx(3, "00c", "00a")]
    main += [_tx(3, f"source{i}", f"target{i}") for i in range(97)]
    duplicate = _tx(3, "extra_from", "extra_to")
    main += [duplicate, duplicate, _tx(3, "last_from", "last_to")]
    tail = [_tx(4, "00a", "00a", 1)]
    rows = train + val + main + tail
    edge_ids = list(range(1000, 1000 + len(rows)))[::-1]
    edge_ids[204], edge_ids[205] = edge_ids[205], edge_ids[204]
    splits = ["train"] * len(train) + ["val"] * len(val) + ["test"] * (len(main) + len(tail))

    with paths["raw"].open("w", encoding="utf-8", newline="") as dst:
        writer = csv.writer(dst)
        writer.writerow([
            "Timestamp", "From Bank", "Account", "To Bank", "Account", "Amount Received",
            "Receiving Currency", "Amount Paid", "Payment Currency", "Payment Format", "Is Laundering",
        ])
        writer.writerows(rows)
    with paths["patterns"].open("w", encoding="utf-8", newline="") as dst:
        for kind, members in (
            ("CYCLE: fixture detail", [main[0], main[0], main[1], train[0]]),
            ("LOOP", tail),
            ("CHAIN", [duplicate, _tx(3, "source0", "absent"), _tx(3, "00a", "00b", 1, paid="1.00")]),
        ):
            dst.write(f"BEGIN LAUNDERING ATTEMPT - {kind}\n")
            csv.writer(dst).writerows(members)
            dst.write(f"END LAUNDERING ATTEMPT - {kind.split(':')[0]}\n\n")
    paths["cache"].mkdir()
    pq.write_table(pa.table({"EdgeID": edge_ids[::-1], "raw_row": list(range(len(rows)))[::-1]}),
                   paths["cache"] / "edge_map.parquet")
    pq.write_table(pa.table({"edge_id": edge_ids, "split": splits}), paths["cache"] / "split_ids.parquet")

    for model in MODELS:
        for seed, val_probs in enumerate(([.2, .6, .25], [.4, .6, .7])):
            export = paths["runs"] / f"{model}_{seed}" / "export"
            export.mkdir(parents=True)
            prob = val_probs + [.1] * 99 + [.95, .95, .75, [.12, .26][seed], .5]
            prob += [.1] * (len(main) - 5) + [.99]
            table = pa.table({
                "edge_id": pa.array(edge_ids[WINDOW_SIZE:], type=pa.int64()),
                "split": pa.array(splits[WINDOW_SIZE:], type=pa.string()),
                "prob": pa.array(prob, type=pa.float32()),
                "label": pa.array([r[-1] for r in rows[WINDOW_SIZE:]], type=pa.int8()),
            })
            if seed == 1:
                table = table.take(pa.array(list(reversed(range(len(table))))))
            pq.write_table(table, export / "edge_scores.parquet")
            _write_metrics(export, model, seed, [0., .5][seed])
    return paths, edge_ids


def _cli(paths: dict) -> subprocess.CompletedProcess:
    args = [str(arg) for key, value in paths.items() for arg in (f"--{key}", value)]
    return subprocess.run([sys.executable, "-m", "ml.post.build", *args], cwd=ROOT,
                          capture_output=True, text=True, encoding="utf-8")


def _assert_success(result):
    assert result.returncode == 0, result.stderr


def _metrics(out: Path) -> dict:
    return json.loads((out / "metrics.json").read_text(encoding="utf-8"))


def test_cli_builds_contract_artifacts_and_test_window_rollups(corpus):
    paths, ids = corpus
    result = _cli(paths)
    _assert_success(result)
    assert "1 rows, 1 positives" in result.stderr
    assert "2 unmatched rows, 1 ambiguous rows" in result.stderr

    out = paths["out"]
    assert validate_artifacts(out) == []
    for name, schema in SCHEMAS.items():
        assert pq.read_schema(out / f"{name}.parquet") == schema
    tx = {r["edge_id"]: r for r in pq.read_table(out / "transactions.parquet").to_pylist()}
    assert len(tx) == len(ids)
    assert tx[ids[204]]["from_bank"] == "001"
    assert tx[ids[204]]["to_acct"] == "00b"
    assert tx[ids[204]]["amount_paid"] == 1.
    assert sum(r["in_tail"] for r in tx.values()) == 1
    metrics = _metrics(out)
    assert metrics["tail_cutoff_ts"] == int(datetime(2022, 9, 4, tzinfo=timezone.utc).timestamp())
    assert metrics["default_model"] == "mega_pna_ens"
    ens = metrics["models"]["mega_pna_ens"]
    assert ens["runs"] == [] and ens["f1_tuned_std"] is None
    assert ens["n_seeds"] == 2 and ens["preliminary"]
    assert ens["f1_argmax_mean"] == pytest.approx(200 / 3)
    assert ens["f1_no_tail_argmax_mean"] == 50.
    assert ens["precision_mean"] == .5 and ens["recall_mean"] == 1.
    scores = pq.read_table(out / "scores.parquet").to_pylist()
    for model in metrics["models"]:
        assert {r["edge_id"] for r in scores if r["model"] == model and r["flagged_b01"]} == {ids[-1]}
    assert {r["model"]: r["prob"] for r in scores if r["edge_id"] == ids[207]} == pytest.approx({
        "mega_pna": .26, "multi_pna_eu": .26, "mega_pna_ens": .19,
    })
    accounts = {r["acct_key"]: r for r in pq.read_table(out / "accounts.parquet").to_pylist()}
    assert {a for a, r in accounts.items() if r["alerted_1pct"]} == {"001:00a", "001:00b", "001:00c"}
    assert (accounts["001:00a"]["n_in"], accounts["001:00a"]["n_out"], accounts["001:00a"]["n_flagged"]) == (2, 2, 3)
    assert accounts["001:00b"]["label_touch"] == 1 and accounts["001:00b"]["label_sender"] == 0
    assert accounts["001:source0"]["in_pattern"] == 1
    ring, = pq.read_table(out / "rings.parquet").to_pylist()
    assert (ring["n_accounts"], ring["n_edges"], ring["total_amount_usd"]) == (3, 4, 31.)
    assert (ring["matched_pattern_id"], ring["matched_type"]) == (0, "CYCLE")
    assert ring["overlap"] == pytest.approx(.4)
    assert set(pq.read_table(out / "ring_edges.parquet")["edge_id"].to_pylist()) == {*ids[204:207], ids[-1]}
    rings = metrics["rings"]
    assert rings["n_patterns_total"] == 3
    assert rings["account_precision_at_1pct"] == pytest.approx(2 / 3)
    assert (rings["A"]["n_caught"], rings["B"]["n_caught"], rings["B"]["n_evaluable"]) == (2, 1, 2)
    assert (rings["A_no_tail"]["n_caught"], rings["B_no_tail"]["n_caught"],
            rings["B_no_tail"]["n_evaluable"]) == (1, 1, 1)


def test_threshold_is_chosen_from_validation(corpus):
    paths, _ = corpus
    _assert_success(_cli(paths))
    models = _metrics(paths["out"])["models"]
    assert models["mega_pna"]["score_seed"] == 1
    assert models["mega_pna"]["threshold"] == pytest.approx(.4)
    assert models["mega_pna_ens"]["threshold"] == pytest.approx(.3)
    assert models["mega_pna"]["threshold_source"] == "val"


def test_near_tie_f1_difference_is_accepted(corpus):
    paths, _ = corpus
    _write_metrics(paths["runs"] / "mega_pna_0" / "export", "mega_pna", 0, 0., test_f1=2 / 3 + 5e-4)
    _assert_success(_cli(paths))


@pytest.mark.parametrize(("mutation", "message"), [
    ("label", "label mismatch"),
    ("f1", "test_f1 mismatch"),
    ("invalid_f1", "test_f1 mismatch"),
    ("edge_id", "label mismatch"),
    ("split", "edge_id/split coverage mismatch"),
])
def test_cli_rejects_misaligned_exports(corpus, mutation, message):
    paths, _ = corpus
    export = paths["runs"] / "mega_pna_0" / "export"
    if mutation == "f1":
        _write_metrics(export, "mega_pna", 0, 0., test_f1=.2)
    elif mutation == "invalid_f1":
        _write_metrics(export, "mega_pna", 0, 0., test_f1=101.)
    else:
        path = export / "edge_scores.parquet"
        table = pq.read_table(path)
        column = table[mutation].to_pylist()
        if mutation == "edge_id":
            column[0], column[1] = column[1], column[0]
        elif mutation == "split":
            column[0] = "test"
        else:
            column[0] = 1 - column[0]
        field = table.schema.field(mutation)
        pq.write_table(table.set_column(table.schema.get_field_index(mutation), field,
                                        pa.array(column, type=field.type)), path)
    result = _cli(paths)
    assert result.returncode != 0
    assert "mega_pna_0/export" in result.stderr and message in result.stderr
    assert not paths["out"].exists()


def test_manifest_tracks_duplicate_partial_and_missing_runs(corpus):
    paths, _ = corpus
    source = paths["runs"] / "mega_pna_0" / "export"
    for name, seed, val_f1, extra in (
        ("wall", 0, .9, {"epochs_run": 1, "stopped_reason": "wall_clock"}),
        ("lower_val", 1, .4, {}),
        ("partial", 2, .9, {"epochs_run": 1, "stopped_reason": "in_progress"}),
        ("wall_only", 3, .9, {"epochs_run": 1, "stopped_reason": "wall_clock"}),
    ):
        export = paths["runs"] / name / "export"
        shutil.copytree(source, export)
        _write_metrics(export, "mega_pna", seed, val_f1, **extra)
    (paths["runs"] / "missing" / "export").mkdir(parents=True)
    _assert_success(_cli(paths))
    manifest = json.loads((paths["out"].parent / "runs_manifest.json").read_text(encoding="utf-8"))
    entries = {r["path"]: r for r in manifest["runs"]}
    assert len(entries) == 9
    assert entries["wall/export"]["status"] == "truncated"
    assert entries["wall/export"]["skip_reason"] == "superseded by mega_pna_0/export"
    assert entries["lower_val/export"]["skip_reason"] == "superseded by mega_pna_1/export"
    assert entries["missing/export"]["skip_reason"] == "missing run_metrics.json"
    assert entries["partial/export"]["f1_no_tail_argmax"] == 50.
    mega = _metrics(paths["out"])["models"]["mega_pna"]
    assert [r["status"] for r in mega["runs"]] == ["complete", "complete", "partial", "truncated"]
    assert mega["n_seeds"] == 2


def test_truncated_seeds_count_when_a_model_has_no_complete_seed(corpus):
    paths, _ = corpus
    for seed in (0, 1):
        _write_metrics(paths["runs"] / f"mega_pna_{seed}" / "export", "mega_pna", seed, [0., .5][seed],
                       epochs_run=1, stopped_reason="wall_clock")
    _write_metrics(paths["runs"] / "multi_pna_eu_0" / "export", "multi_pna_eu", 0, 0.,
                   epochs_run=1, stopped_reason="wall_clock")
    _assert_success(_cli(paths))
    models = _metrics(paths["out"])["models"]
    assert [r["status"] for r in models["mega_pna"]["runs"]] == ["truncated", "truncated"]
    assert models["mega_pna"]["n_seeds"] == 2 and "mega_pna_ens" in models
    assert [r["status"] for r in models["multi_pna_eu"]["runs"]] == ["truncated", "complete"]
    assert models["multi_pna_eu"]["n_seeds"] == 1


def test_f1_std_is_the_sample_std_of_per_seed_values(corpus):
    paths, ids = corpus
    export = paths["runs"] / "mega_pna_1" / "export"
    scores = export / "edge_scores.parquet"
    table = pq.read_table(scores)
    prob = table["prob"].to_pylist()
    prob[table["edge_id"].to_pylist().index(ids[209])] = .6
    field = table.schema.field("prob")
    pq.write_table(table.set_column(table.schema.get_field_index("prob"), field,
                                    pa.array(prob, type=field.type)), scores)
    _write_metrics(export, "mega_pna", 1, .5, test_f1=4 / 7)
    _assert_success(_cli(paths))
    model = _metrics(paths["out"])["models"]["mega_pna"]
    assert model["n_seeds"] == 2
    for metric in ("f1_argmax", "f1_tuned"):
        values = [run[metric] for run in model["runs"]]
        assert values[0] != values[1]
        assert model[f"{metric}_std"] == pytest.approx(statistics.stdev(values))


def test_single_complete_seed_and_rounded_trainer_f1(corpus):
    paths, _ = corpus
    for name in ("mega_pna_0", "mega_pna_1", "multi_pna_eu_0"):
        shutil.rmtree(paths["runs"] / name)
    export = paths["runs"] / "multi_pna_eu_1" / "export"
    scores = export / "edge_scores.parquet"
    table = pq.read_table(scores)
    pq.write_table(table.replace_schema_metadata({b"mulenet.best": b'{"test_f1": 0.6667}'}), scores)
    _write_metrics(export, "multi_pna_eu", 1, .5, test_f1=.6667)
    _assert_success(_cli(paths))
    metrics = _metrics(paths["out"])
    assert metrics["default_model"] == "multi_pna_eu"
    assert list(metrics["models"]) == ["multi_pna_eu"]
    model = metrics["models"]["multi_pna_eu"]
    assert model["f1_argmax_mean"] == pytest.approx(200 / 3)
    assert model["f1_argmax_std"] is None and model["n_seeds"] == 1

    _write_metrics(export, "multi_pna_eu", 1, 50., test_f1=200 / 3)
    _assert_success(_cli(paths))
    model = _metrics(paths["out"])["models"]["multi_pna_eu"]
    assert model["runs"][0]["val_f1"] == 50.
    assert model["f1_argmax_mean"] == pytest.approx(200 / 3)
