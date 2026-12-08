"""Prove export alignment, tune validation thresholds, and summarize runs."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, stdev

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .contract import B_FRACTION, MIN_COMPLETE_SEEDS

TRAINED_MODELS = ("multi_pna_eu", "mega_pna")
ENSEMBLE = "mega_pna_ens"
SCORE_SCHEMA = pa.schema([
    ("edge_id", pa.int64()), ("split", pa.string()), ("prob", pa.float32()), ("label", pa.int8()),
])
# The trainer logs argmax over log-softmax; the export stores exp(log p1). Near-ties at 0.5 can flip a few
# edges between the two, so F1 is compared within 0.001 (0-1 scale); labels are still checked exactly.
F1_TOLERANCE = 1e-3


@dataclass
class Run:
    scores: Path
    entry: dict
    logged: dict
    summary: dict | None = None
    evaluation: dict | None = None


def discover_runs(root: Path) -> tuple[list[Run], list[dict]]:
    if not root.is_dir():
        raise ValueError(f"{root}: runs directory does not exist")
    exports = {path for path in root.rglob("export") if path.is_dir()}
    if root.name == "export":
        exports.add(root)
    runs, manifest = [], []
    for export in sorted(exports):
        scores = export / "edge_scores.parquet"
        metrics = export / "run_metrics.json"
        entry = {"path": export.relative_to(root).as_posix(), "status": "skipped"}
        manifest.append(entry)
        try:
            logged = json.loads(metrics.read_text(encoding="utf-8"))
            for key in ("model", "code_version", "stopped_reason"):
                if not isinstance(logged[key], str):
                    raise ValueError(f"{key} must be a string")
            for key in ("seed", "epochs_run", "target_epochs"):
                if type(logged[key]) is not int:
                    raise ValueError(f"{key} must be an integer")
            if type(logged["val_f1"]) not in (int, float) or not 0 <= logged["val_f1"] <= 100:
                raise ValueError("val_f1 must be a finite F1 value between 0 and 100")
            if logged["model"] not in TRAINED_MODELS:
                raise ValueError(f"unsupported model {logged['model']!r}")
        except (OSError, ValueError, TypeError, KeyError) as exc:
            entry["skip_reason"] = ("missing run_metrics.json" if not metrics.is_file()
                                    else f"invalid run_metrics.json ({exc})")
            continue
        status = "partial"
        if logged["epochs_run"] == logged["target_epochs"]:
            status = "complete"
        elif logged["stopped_reason"] == "wall_clock":
            status = "truncated"
        for key in ("model", "seed", "epochs_run", "target_epochs", "stopped_reason", "val_f1"):
            entry[key] = logged[key]
        entry["status"] = status
        if not scores.is_file():
            entry["skip_reason"] = "missing edge_scores.parquet"
            continue
        runs.append(Run(scores, entry, logged))
    return runs, manifest


def _validate_scores(db: duckdb.DuckDBPyConnection, run: Run, expected: int) -> dict:
    schema = pq.read_schema(run.scores)
    if set(schema.names) != set(SCORE_SCHEMA.names) or any(
        schema.field(field.name).type != field.type for field in SCORE_SCHEMA
    ):
        raise ValueError("edge_scores.parquet has an unexpected schema")
    n_rows, n_unique, n_bad_id, n_bad_label, n_bad_prob = db.execute("""
        SELECT count(*), count(DISTINCT s.edge_id),
               count(*) FILTER (WHERE t.split IS DISTINCT FROM s.split
                                OR s.split IS NULL OR s.split NOT IN ('val', 'test')),
               count(*) FILTER (WHERE s.label IS DISTINCT FROM t.is_laundering),
               count(*) FILTER (WHERE s.prob IS NULL OR NOT isfinite(s.prob) OR s.prob NOT BETWEEN 0 AND 1)
        FROM run_scores s LEFT JOIN transactions t USING (edge_id)
    """).fetchone()
    errors = []
    if n_rows != expected or n_unique != n_rows or n_bad_id:
        errors.append(f"edge_id/split coverage mismatch ({n_rows} rows, {n_unique} unique IDs, "
                      f"{n_bad_id} wrong IDs or splits, expected {expected} rows)")
    if n_bad_label:
        errors.append(f"label mismatch against raw Is Laundering on {n_bad_label} rows")
    if n_bad_prob:
        errors.append(f"{n_bad_prob} invalid probabilities")
    if errors:
        raise ValueError("\n".join(errors))
    return schema.metadata or {}


def _f1(tp, predicted, positives):
    denominator = predicted + positives
    return 2 * tp / denominator if denominator else 0.0


def _curve(prob: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(prob)[::-1]
    ordered = prob[order]
    last = np.flatnonzero(np.r_[ordered[1:] != ordered[:-1], True])
    return ordered[last], np.cumsum(labels[order], dtype=np.int64)[last], last + 1


def tune_threshold(prob: np.ndarray, labels: np.ndarray) -> float:
    """Maximize validation F1 with inclusive flags and prefer higher thresholds on ties."""
    candidates, tp, predicted = _curve(prob, labels)
    return float(candidates[np.argmax(2 * tp / (predicted + labels.sum()))])


def _evaluate(db: duckdb.DuckDBPyConnection) -> tuple[dict, float]:
    val = db.execute("SELECT prob, label FROM run_scores WHERE split = 'val'").fetchnumpy()
    threshold = tune_threshold(val["prob"], val["label"])
    test = db.execute("""
        SELECT s.prob, s.label, t.in_tail
        FROM run_scores s JOIN transactions t USING (edge_id) WHERE s.split = 'test'
    """).fetchnumpy()
    prob, true = test["prob"], test["label"] == 1
    argmax, tuned, main = prob > 0.5, prob >= threshold, ~test["in_tail"]
    positives = int(true.sum())
    tp, predicted = int((argmax & true).sum()), int(argmax.sum())
    pr_auc = 0.0
    if positives:
        _, curve_tp, curve_pred = _curve(prob, true)
        precision = np.r_[1., curve_tp / curve_pred]
        pr_auc = float(np.dot(np.diff(np.r_[0, curve_tp]) / positives,
                              (precision[:-1] + precision[1:]) / 2))
    return {
        "threshold": threshold,
        "f1_argmax": 100 * _f1(tp, predicted, positives),
        "f1_tuned": 100 * _f1(int((tuned & true).sum()), int(tuned.sum()), positives),
        "f1_no_tail_argmax": 100 * _f1(int((argmax & true & main).sum()), int((argmax & main).sum()),
                                     int((true & main).sum())),
        "precision": tp / predicted if predicted else 0.0,
        "recall": tp / positives if positives else 0.0,
        "pr_auc": pr_auc,
    }, _f1(int(((val["prob"] > 0.5) & (val["label"] == 1)).sum()),
           int((val["prob"] > 0.5).sum()), int(val["label"].sum()))


def _check_f1(run: Run, actual: float, val_argmax: float) -> int:
    reported = run.logged.get("test_f1")
    if type(reported) not in (int, float) or not 0 <= reported <= 100:
        raise ValueError("test_f1 mismatch: expected a finite reported value between 0 and 100")
    if max(reported, run.logged["val_f1"]) > 1:
        scales = (100,)
    else:
        scales = tuple(sorted((1, 100), key=lambda s: abs(val_argmax * s - run.logged["val_f1"])))
    for scale in scales:
        comparable = actual * scale / 100
        if abs(comparable - reported) <= F1_TOLERANCE * scale:
            return scale
    raise ValueError(f"test_f1 mismatch: recomputed {actual / 100:.10g} (0-1), "
                     f"trainer reported {reported:.10g}; argmax predicts 1 when prob > 0.5")


def _model_block(runs: list[dict], evaluations: list[dict], threshold: float,
                 n_seeds: int, score_seed: int | None) -> dict:
    block = {
        "runs": runs, "n_seeds": n_seeds, "preliminary": n_seeds < MIN_COMPLETE_SEEDS,
        "score_seed": score_seed, "threshold": threshold, "threshold_source": "val",
    }
    for metric in ("f1_argmax", "f1_tuned", "f1_no_tail_argmax", "precision", "recall", "pr_auc"):
        values = [evaluation[metric] for evaluation in evaluations]
        block[f"{metric}_mean"] = fmean(values)
        if metric.startswith("f1"):
            block[f"{metric}_std"] = stdev(values) if len(values) > 1 else None
    return block


def _add_scores(db: duckdb.DuckDBPyConnection, model: str, threshold: float, budget: int) -> None:
    db.execute("""
        INSERT INTO scores
        SELECT edge_id, ?, prob, prob >= ?,
               row_number() OVER (ORDER BY prob DESC, edge_id ASC) <= ?
        FROM run_scores WHERE split = 'test'
    """, [model, threshold, budget])


def analyze_runs(db: duckdb.DuckDBPyConnection, runs: list[Run]) -> dict:
    counts = dict(db.execute("SELECT split, count(*) FROM transactions GROUP BY split").fetchall())
    if not counts.get("val") or not counts.get("test"):
        raise ValueError("both validation and test splits must be nonempty")
    expected = counts["val"] + counts["test"]
    budget = math.ceil(B_FRACTION * counts["test"])
    kept: dict[tuple[str, int], Run] = {}
    for run in runs:
        logging.info("Checking export %s", run.entry["path"])
        try:
            db.read_parquet(str(run.scores)).create_view("run_scores", replace=True)
            _validate_scores(db, run, expected)
            run.evaluation, val_argmax = _evaluate(db)
            scale = _check_f1(run, run.evaluation["f1_argmax"], val_argmax)
        except (OSError, ValueError, duckdb.Error, pa.ArrowException) as exc:
            run.entry["error"] = str(exc)
            raise ValueError(f"{run.entry['path']}: {exc}") from exc
        run.summary = {key: run.entry[key] for key in ("seed", "epochs_run", "target_epochs", "status")}
        run.summary.update(
            code_version=run.logged["code_version"], val_f1=100 * run.logged["val_f1"] / scale,
            **{key: run.evaluation[key] for key in ("f1_argmax", "f1_tuned", "pr_auc")},
        )
        run.entry["f1_no_tail_argmax"] = run.evaluation["f1_no_tail_argmax"]
        key = run.entry["model"], run.entry["seed"]
        winner = kept.get(key)
        if winner is None or ((run.summary["epochs_run"], run.summary["val_f1"])
                              > (winner.summary["epochs_run"], winner.summary["val_f1"])):
            kept[key] = run
    for run in runs:
        winner = kept[run.entry["model"], run.entry["seed"]]
        if run is not winner:
            run.entry["skip_reason"] = f"superseded by {winner.entry['path']}"

    db.execute("""
        CREATE TEMP TABLE scores (edge_id BIGINT, model VARCHAR, prob FLOAT,
                                  flagged BOOLEAN, flagged_b01 BOOLEAN)
    """)
    models = {}
    for model in TRAINED_MODELS:
        all_runs = [run for (name, _), run in sorted(kept.items()) if name == model]
        usable = ([run for run in all_runs if run.entry["status"] == "complete"]
                  or [run for run in all_runs if run.entry["status"] == "truncated"])
        done = sorted(usable, key=lambda run: (run.summary["val_f1"], run.summary["seed"]))
        if not done:
            for run in all_runs:
                run.entry["skip_reason"] = f"{model} has no complete or truncated runs"
            continue
        median_run = done[len(done) // 2]
        threshold = median_run.evaluation["threshold"]
        db.read_parquet(str(median_run.scores)).create_view("run_scores", replace=True)
        _add_scores(db, model, threshold, budget)
        models[model] = _model_block([run.summary for run in all_runs],
                                     [run.evaluation for run in done], threshold, len(done),
                                     median_run.summary["seed"])
        if model == "mega_pna" and len(done) >= 2:
            db.sql("""
                SELECT edge_id, any_value(split) AS split, avg(prob)::FLOAT AS prob, any_value(label) AS label
                FROM read_parquet(?) GROUP BY edge_id
            """, params=[[str(run.scores) for run in done]]).create_view("run_scores", replace=True)
            evaluation, _ = _evaluate(db)
            _add_scores(db, ENSEMBLE, evaluation["threshold"], budget)
            models[ENSEMBLE] = _model_block([], [evaluation], evaluation["threshold"], len(done), None)
        logging.info("%s: %d %s seeds, score seed %d", model, len(done), done[0].entry["status"],
                     median_run.summary["seed"])
    if not models:
        raise ValueError("no model has a complete or truncated run")
    return models
