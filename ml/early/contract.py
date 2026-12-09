"""Early-warning artifact contract: schemas and a validator (docs/early-warning.md section 4)."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ml.post.contract import _check_edge_refs, _check_enum, _check_in_test, _load

EARLY_SCORERS = ("early_gbt", "early_ctx", "mega_pna_ens")
CADENCES = ("realtime", "hourly", "daily", "end_of_window")
CRITERIA = ("edge", "account")
SUBSETS = ("all", "no_tail")
CASE_STATUSES = ("new", "investigating", "escalated", "closed_confirmed", "closed_false_positive")
CASE_LABELS = ("confirmed", "false_positive")
CASE_ACTIONS = ("status", "assign", "note", "feedback")
EARLY_SCHEMA_VERSION = 1
MAX_REASON_RANK = 3


def _field(name: str, type_: pa.DataType, nullable: bool = False) -> pa.Field:
    return pa.field(name, type_, nullable=nullable)


EARLY_SCHEMAS: dict[str, pa.Schema] = {
    "early_scores": pa.schema([
        _field("edge_id", pa.int64()),
        _field("prob", pa.float32()),
        _field("flagged", pa.bool_()),
        _field("flagged_ctx", pa.bool_()),
    ]),
    "early_reasons": pa.schema([
        _field("edge_id", pa.int64()),
        _field("rank", pa.int8()),
        _field("feature", pa.string()),
        _field("value", pa.float64(), nullable=True),
        _field("contribution", pa.float32()),
    ]),
    "early_rings": pa.schema([
        _field("ring_id", pa.int32()),
        _field("n_accounts", pa.int32()),
        _field("n_edges", pa.int32()),
        _field("first_alert_ts", pa.int64()),
        _field("last_ts", pa.int64()),
        _field("usd_total", pa.float64()),
        _field("max_prob", pa.float32()),
        _field("matched_pattern_id", pa.int32(), nullable=True),
        _field("matched_type", pa.string(), nullable=True),
        _field("overlap", pa.float32(), nullable=True),
    ]),
    "early_ring_edges": pa.schema([
        _field("ring_id", pa.int32()),
        _field("edge_id", pa.int64()),
    ]),
    "early_watchlist": pa.schema([
        _field("ring_id", pa.int32()),
        _field("rank", pa.int16()),
        _field("acct_key", pa.string()),
        _field("score", pa.float32()),
        _field("links", pa.int32()),
        _field("in_pattern", pa.int8()),
    ]),
    "earliness": pa.schema([
        _field("scorer", pa.string()),
        _field("cadence", pa.string()),
        _field("criterion", pa.string()),
        _field("subset", pa.string()),
        _field("pattern_id", pa.int32()),
        _field("type", pa.string()),
        _field("start_ts", pa.int64()),
        _field("end_ts", pa.int64()),
        _field("n_transfers", pa.int32()),
        _field("n_accounts", pa.int32()),
        _field("usd_total", pa.float64()),
        _field("caught", pa.bool_()),
        _field("detect_ts", pa.int64(), nullable=True),
        _field("lead_hours", pa.float64(), nullable=True),
        _field("transfers_at_alert", pa.int32(), nullable=True),
        _field("accounts_at_alert", pa.int32(), nullable=True),
        _field("usd_at_alert", pa.float64(), nullable=True),
    ]),
}
EARLY_FILES = (*(f"{name}.parquet" for name in EARLY_SCHEMAS), "early.json")


def has_early(directory: Path) -> bool:
    return all((Path(directory) / name).is_file() for name in EARLY_FILES)

_INT = (int,)
_NUM = (int, float)
_NUM_OR_NULL = (int, float, type(None))
_INTERVAL = "interval"

_MODEL_KEYS = {
    "name": (str,),
    "threshold": _NUM,
    "threshold_low": _NUM,
    "val_f1": _NUM,
    "test_f1": _NUM,
    "test_f1_no_tail": _NUM,
    "test_f1_ctx": _NUM,
    "precision": _NUM,
    "recall": _NUM,
    "pr_auc": _NUM,
    "n_features": _INT,
    "train_rows": _INT,
    "best_iteration": _INT,
}

_SUMMARY_KEYS = {
    "scorer": (str,),
    "causal": (bool,),
    "cadence": (str,),
    "criterion": (str,),
    "subset": (str,),
    "n_patterns": _INT,
    "caught": _INT,
    "catch_rate": _NUM,
    "catch_rate_ci": _INTERVAL,
    "median_lead_hours": _NUM_OR_NULL,
    "median_lead_ci": _INTERVAL,
    "caught_at_start": _INT,
    "median_lead_hours_later": _NUM_OR_NULL,
    "median_transfer_share": _NUM_OR_NULL,
    "median_accounts_at_alert": _NUM_OR_NULL,
    "usd_before_share": _NUM_OR_NULL,
    "caught_within_24h": _NUM,
    "alerts_per_day": _NUM,
}

# A tuple lists the allowed types, a one-element list means a list of objects of that spec, and
# "interval" means null or a [low, high] pair of numbers.
EARLY_JSON_KEYS: dict = {
    "schema_version": _INT,
    "model": _MODEL_KEYS,
    "features": [{"feature": (str,), "label": (str,), "gain_share": _NUM}],
    "summary": [_SUMMARY_KEYS],
    "rings": {
        "n_rings": _INT,
        "matched": _INT,
        "watchlist_precision": _NUM,
        "watchlist_base_rate": _NUM,
    },
    "window": {"start_ts": _INT, "end_ts": _INT},
    "tail_cutoff_ts": _INT,
}


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_spec(label: str, obj: object, spec: object) -> list[str]:
    if spec == _INTERVAL:
        if obj is None or (isinstance(obj, list) and len(obj) == 2 and all(map(_is_number, obj))):
            return []
        return [f"early.json: '{label}' must be null or a [low, high] pair of numbers"]
    if isinstance(spec, tuple):
        if not isinstance(obj, spec) or (isinstance(obj, bool) and bool not in spec):
            return [f"early.json: '{label}' has wrong type {type(obj).__name__}"]
        return []
    if isinstance(spec, list):
        if not isinstance(obj, list):
            return [f"early.json: '{label}' must be a list"]
        return [e for i, item in enumerate(obj) for e in _check_spec(f"{label}[{i}]", item, spec[0])]
    if not isinstance(obj, dict):
        return [f"early.json: '{label}' must be an object"]
    errors = []
    for key, sub in spec.items():
        if key not in obj:
            errors.append(f"early.json: '{label}' is missing key '{key}'")
        else:
            errors += _check_spec(f"{label}.{key}", obj[key], sub)
    errors += [f"early.json: '{label}' has unexpected key '{key}'" for key in obj if key not in spec]
    return errors


def _check_semantics(early: dict) -> list[str]:
    errors = []
    if early["schema_version"] != EARLY_SCHEMA_VERSION:
        errors.append(f"early.json: 'schema_version' must be {EARLY_SCHEMA_VERSION}")
    for i, row in enumerate(early["summary"]):
        for column, allowed in (("scorer", EARLY_SCORERS), ("cadence", CADENCES),
                                ("criterion", CRITERIA), ("subset", SUBSETS)):
            if row[column] not in allowed:
                errors.append(f"early.json: 'summary[{i}].{column}' must be one of {list(allowed)}")
    return errors


def _check_early_json(path: Path) -> tuple[dict | None, list[str]]:
    if not path.is_file():
        return None, ["early.json: file is missing"]
    try:
        early = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return None, [f"early.json: invalid JSON ({exc})"]
    errors = _check_spec("early", early, EARLY_JSON_KEYS)
    return (None if errors else early), errors or _check_semantics(early)


def _check_subset(table: pa.Table, column: str, parent: pa.Table, parent_column: str, file: str,
                  parent_file: str) -> list[str]:
    missing = table[column].filter(pc.invert(pc.is_in(table[column], value_set=parent[parent_column])))
    if len(missing):
        return [f"{file}: {len(missing)} {column} values not in {parent_file}, "
                f"e.g. {pc.unique(missing).to_pylist()[:5]}"]
    return []


def validate_early(directory: Path) -> list[str]:
    directory = Path(directory)
    errors: list[str] = []
    tables: dict[str, pa.Table] = {}
    for name, schema in EARLY_SCHEMAS.items():
        table, errs = _load(directory / f"{name}.parquet", schema)
        errors += errs
        if table is not None:
            tables[name] = table
    early, json_errors = _check_early_json(directory / "early.json")
    errors += json_errors

    scores = tables.get("early_scores")
    transactions = directory / "transactions.parquet"
    if scores is not None and transactions.is_file():
        tx = pq.read_table(transactions, columns=["edge_id", "split"])
        errors += _check_edge_refs(tx, scores, "early_scores.parquet")
        errors += _check_in_test(tx, scores, "early_scores.parquet")
    if scores is not None:
        if len(pc.unique(scores["edge_id"])) != len(scores):
            errors.append("early_scores.parquet: edge_id is not unique")
        for name in ("early_reasons", "early_ring_edges"):
            if name in tables:
                errors += _check_subset(tables[name], "edge_id", scores, "edge_id",
                                        f"{name}.parquet", "early_scores.parquet")
    rings = tables.get("early_rings")
    if rings is not None:
        for name in ("early_ring_edges", "early_watchlist"):
            if name in tables:
                errors += _check_subset(tables[name], "ring_id", rings, "ring_id",
                                        f"{name}.parquet", "early_rings.parquet")
    reasons = tables.get("early_reasons")
    if reasons is not None:
        ranks = pc.min_max(reasons["rank"]) if len(reasons) else None
        if ranks is not None and (ranks["min"].as_py() < 1 or ranks["max"].as_py() > MAX_REASON_RANK):
            errors.append(f"early_reasons.parquet: column 'rank' must lie in 1..{MAX_REASON_RANK}")
        if early is not None:
            known = pa.array([row["feature"] for row in early["features"]], type=pa.string())
            errors += _check_subset(reasons, "feature", pa.table({"feature": known}), "feature",
                                    "early_reasons.parquet", "early.json features")
    earliness = tables.get("earliness")
    if earliness is not None:
        for column, allowed in (("scorer", EARLY_SCORERS), ("cadence", CADENCES),
                                ("criterion", CRITERIA), ("subset", SUBSETS)):
            errors += _check_enum(earliness, "earliness.parquet", column, allowed)
    return errors
