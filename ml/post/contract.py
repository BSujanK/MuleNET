"""Artifact contract: schemas for the merged artifacts and a validator (design section 3.2)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

SPLITS = ("train", "val", "test")
MODELS = ("multi_pna_eu", "mega_pna", "mega_pna_ens", "gbt_baseline")
RUN_STATUSES = ("complete", "truncated", "partial")
SCHEMA_VERSION = 2
B_FRACTION = 0.001
ALERT_FRACTION = 0.01
MIN_COMPLETE_SEEDS = 3


def _field(name: str, type_: pa.DataType, nullable: bool = False) -> pa.Field:
    return pa.field(name, type_, nullable=nullable)


SCHEMAS: dict[str, pa.Schema] = {
    "transactions": pa.schema([
        _field("edge_id", pa.int64()),
        _field("ts", pa.int64()),
        _field("from_acct", pa.string()),
        _field("from_bank", pa.string()),
        _field("to_acct", pa.string()),
        _field("to_bank", pa.string()),
        _field("amount_paid", pa.float64()),
        _field("pay_cur", pa.string()),
        _field("amount_recv", pa.float64()),
        _field("recv_cur", pa.string()),
        _field("pay_format", pa.string()),
        _field("is_laundering", pa.int8()),
        _field("split", pa.string()),
        _field("in_tail", pa.bool_()),
    ]),
    "scores": pa.schema([
        _field("edge_id", pa.int64()),
        _field("model", pa.string()),
        _field("prob", pa.float32()),
        _field("flagged", pa.bool_()),
        _field("flagged_b01", pa.bool_()),
    ]),
    "accounts": pa.schema([
        _field("acct_key", pa.string()),
        _field("risk_max", pa.float32()),
        _field("risk_mean", pa.float32()),
        _field("n_in", pa.int32()),
        _field("n_out", pa.int32()),
        _field("n_flagged", pa.int32()),
        _field("label_touch", pa.int8()),
        _field("label_sender", pa.int8()),
        _field("in_pattern", pa.int8()),
        _field("alerted_1pct", pa.bool_()),
        _field("ring_id", pa.int32(), nullable=True),
    ]),
    "rings": pa.schema([
        _field("ring_id", pa.int32()),
        _field("n_accounts", pa.int32()),
        _field("n_edges", pa.int32()),
        _field("total_amount_usd", pa.float64(), nullable=True),
        _field("max_risk", pa.float32()),
        _field("first_ts", pa.int64()),
        _field("last_ts", pa.int64()),
        _field("matched_pattern_id", pa.int32(), nullable=True),
        _field("matched_type", pa.string(), nullable=True),
        _field("overlap", pa.float32()),
    ]),
    "ring_edges": pa.schema([
        _field("ring_id", pa.int32()),
        _field("edge_id", pa.int64()),
    ]),
    "patterns": pa.schema([
        _field("pattern_id", pa.int32()),
        _field("type", pa.string()),
        _field("edge_id", pa.int64()),
    ]),
}

_INT = (int,)
_NUM = (int, float)
_NUM_OR_NULL = (int, float, type(None))
_INT_OR_NULL = (int, type(None))

_RUN_KEYS = {
    "seed": _INT,
    "epochs_run": _INT,
    "target_epochs": _INT,
    "status": (str,),
    "code_version": (str,),
    "val_f1": _NUM,
    "f1_argmax": _NUM,
    "f1_tuned": _NUM,
    "pr_auc": _NUM,
}

_RING_RECALL_KEYS = {
    "value": _NUM,
    "n_caught": _INT,
    "n_evaluable": _INT,
    "budget": _INT,
    "criterion": (str,),
    "tail_included": (bool,),
}

# "*" matches every key of the object; a one-element list means a list of objects of that spec.
METRICS_KEYS: dict = {
    "schema_version": _INT,
    "default_model": (str,),
    "tail_cutoff_ts": _INT,
    "models": {"*": {
        "runs": [_RUN_KEYS],
        "n_seeds": _INT,
        "preliminary": (bool,),
        "score_seed": _INT_OR_NULL,
        "f1_argmax_mean": _NUM,
        "f1_argmax_std": _NUM_OR_NULL,
        "f1_tuned_mean": _NUM,
        "f1_tuned_std": _NUM_OR_NULL,
        "threshold": _NUM,
        "threshold_source": (str,),
        "f1_no_tail_argmax_mean": _NUM,
        "f1_no_tail_argmax_std": _NUM_OR_NULL,
        "precision_mean": _NUM,
        "recall_mean": _NUM,
        "pr_auc_mean": _NUM,
    }},
    "rings": {
        "A": _RING_RECALL_KEYS,
        "A_no_tail": _RING_RECALL_KEYS,
        "B": _RING_RECALL_KEYS,
        "B_no_tail": _RING_RECALL_KEYS,
        "account_precision_at_1pct": _NUM,
        "n_patterns_total": _INT,
    },
    "published": {"*": {
        "f1_mean": _NUM,
        "f1_std": _NUM,
        "source": (str,),
    }},
}

_MAX_EXAMPLES = 5


def _load(path: Path, schema: pa.Schema) -> tuple[pa.Table | None, list[str]]:
    if not path.is_file():
        return None, [f"{path.name}: file is missing"]
    table = pq.read_table(path)
    errors = []
    have = {f.name: f for f in table.schema}
    for field in schema:
        if field.name not in have:
            errors.append(f"{path.name}: missing column '{field.name}'")
        elif have[field.name].type != field.type:
            errors.append(
                f"{path.name}: column '{field.name}' has type {have[field.name].type}, expected {field.type}"
            )
        elif not field.nullable and table.column(field.name).null_count:
            errors.append(f"{path.name}: column '{field.name}' contains nulls but is not nullable")
    for name in have:
        if name not in schema.names:
            errors.append(f"{path.name}: unexpected column '{name}'")
    return (None if errors else table), errors


def _check_enum(table: pa.Table, file: str, column: str, allowed: tuple[str, ...]) -> list[str]:
    bad = pc.unique(table[column].filter(pc.invert(pc.is_in(table[column], value_set=pa.array(allowed)))))
    if len(bad):
        return [f"{file}: column '{column}' has values outside {list(allowed)}: {bad.to_pylist()[:_MAX_EXAMPLES]}"]
    return []


def _check_transactions(tx: pa.Table) -> list[str]:
    errors = _check_enum(tx, "transactions.parquet", "split", SPLITS)
    n_unique = len(pc.unique(tx["edge_id"]))
    if n_unique != len(tx):
        errors.append(f"transactions.parquet: edge_id is not unique ({len(tx) - n_unique} duplicates)")

    ids = {s: set(tx["edge_id"].filter(pc.equal(tx["split"], s)).to_pylist()) for s in SPLITS}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = ids[a] & ids[b]
        if shared:
            errors.append(
                f"transactions.parquet: {a} and {b} splits overlap on {len(shared)} edge_ids, "
                f"e.g. {sorted(shared)[:_MAX_EXAMPLES]}"
            )

    bounds = {}
    for s in SPLITS:
        ts = tx["ts"].filter(pc.equal(tx["split"], s))
        if len(ts):
            mm = pc.min_max(ts)
            bounds[s] = (mm["min"].as_py(), mm["max"].as_py())
    for a, b in (("train", "val"), ("val", "test"), ("train", "test")):
        if a in bounds and b in bounds and bounds[a][1] > bounds[b][0]:
            errors.append(
                f"transactions.parquet: timestamps out of order: {a} max ts {bounds[a][1]} "
                f"> {b} min ts {bounds[b][0]}"
            )
    return errors


def _check_edge_refs(tx: pa.Table, table: pa.Table, file: str) -> list[str]:
    dangling = table["edge_id"].filter(pc.invert(pc.is_in(table["edge_id"], value_set=tx["edge_id"])))
    if len(dangling):
        return [
            f"{file}: {len(dangling)} edge_id values not in transactions, "
            f"e.g. {pc.unique(dangling).to_pylist()[:_MAX_EXAMPLES]}"
        ]
    return []


def _check_in_test(tx: pa.Table, table: pa.Table, file: str) -> list[str]:
    test_ids = tx["edge_id"].filter(pc.equal(tx["split"], "test"))
    outside = table["edge_id"].filter(pc.invert(pc.is_in(table["edge_id"], value_set=test_ids)))
    if len(outside):
        return [f"{file}: {len(outside)} edges are outside the test split"]
    return []


def _check_spec(label: str, obj: object, spec: object) -> list[str]:
    if isinstance(spec, tuple):
        if not isinstance(obj, spec) or (isinstance(obj, bool) and bool not in spec):
            return [f"metrics.json: '{label}' has wrong type {type(obj).__name__}"]
        return []
    if isinstance(spec, list):
        if not isinstance(obj, list):
            return [f"metrics.json: '{label}' must be a list"]
        return [e for i, item in enumerate(obj) for e in _check_spec(f"{label}[{i}]", item, spec[0])]
    if not isinstance(obj, dict):
        return [f"metrics.json: '{label}' must be an object"]
    errors = []
    if "*" in spec:
        if not obj:
            errors.append(f"metrics.json: '{label}' must not be empty")
        for key, value in obj.items():
            if key not in MODELS:
                errors.append(f"metrics.json: '{label}.{key}' is not one of {list(MODELS)}")
            errors += _check_spec(f"{label}.{key}", value, spec["*"])
        return errors
    for key, sub in spec.items():
        if key not in obj:
            errors.append(f"metrics.json: '{label}' is missing key '{key}'")
        else:
            errors += _check_spec(f"{label}.{key}", obj[key], sub)
    for key in obj:
        if key not in spec:
            errors.append(f"metrics.json: '{label}' has unexpected key '{key}'")
    return errors


def _check_metrics_semantics(metrics: dict) -> list[str]:
    errors = []
    if metrics["schema_version"] != SCHEMA_VERSION:
        errors.append(f"metrics.json: 'schema_version' must be {SCHEMA_VERSION}")
    if metrics["default_model"] not in metrics["models"]:
        errors.append("metrics.json: 'default_model' is not a key of 'models'")
    for model, block in metrics["models"].items():
        if block["threshold_source"] != "val":
            errors.append(f"metrics.json: 'models.{model}.threshold_source' must be 'val'")
        if block["preliminary"] != (block["n_seeds"] < MIN_COMPLETE_SEEDS):
            errors.append(f"metrics.json: 'models.{model}.preliminary' must equal n_seeds < {MIN_COMPLETE_SEEDS}")
        for i, run in enumerate(block["runs"]):
            if run["status"] not in RUN_STATUSES:
                errors.append(f"metrics.json: 'models.{model}.runs[{i}].status' must be one of {list(RUN_STATUSES)}")
    return errors


def _check_metrics(path: Path) -> list[str]:
    if not path.is_file():
        return ["metrics.json: file is missing"]
    try:
        metrics = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"metrics.json: invalid JSON ({exc})"]
    return _check_spec("metrics", metrics, METRICS_KEYS) or _check_metrics_semantics(metrics)


def _check_flag_budgets(tx: pa.Table, scores: pa.Table, accounts: pa.Table) -> list[str]:
    errors = []
    n_test = len(tx.filter(pc.equal(tx["split"], "test")))
    want = math.ceil(B_FRACTION * n_test)
    for model in pc.unique(scores["model"]).to_pylist():
        got = pc.sum(scores["flagged_b01"].filter(pc.equal(scores["model"], model))).as_py() or 0
        if abs(got - want) > 1:
            errors.append(
                f"scores.parquet: model '{model}' has {got} flagged_b01 edges, expected "
                f"{want} (ceil({B_FRACTION} x {n_test} test edges), +-1 for ties)"
            )

    test = tx.filter(pc.equal(tx["split"], "test"))
    keys = pc.binary_join_element_wise(test["from_bank"], test["from_acct"], ":")
    recv = pc.binary_join_element_wise(test["to_bank"], test["to_acct"], ":")
    eligible = set(keys.to_pylist()) | set(recv.to_pylist())
    rows = accounts.select(["acct_key", "risk_max", "alerted_1pct"]).to_pylist()
    alerted = [r for r in rows if r["alerted_1pct"]]
    outside = [r["acct_key"] for r in alerted if r["acct_key"] not in eligible]
    if outside:
        errors.append(f"accounts.parquet: alerted_1pct accounts without test edges: {outside[:_MAX_EXAMPLES]}")
    want_alerts = math.ceil(ALERT_FRACTION * len(eligible))
    if abs(len(alerted) - want_alerts) > 1:
        errors.append(
            f"accounts.parquet: {len(alerted)} accounts have alerted_1pct, expected {want_alerts} "
            f"(ceil({ALERT_FRACTION} x {len(eligible)} accounts with test edges), +-1 for ties)"
        )
    rest = [r["risk_max"] for r in rows if not r["alerted_1pct"] and r["acct_key"] in eligible]
    if alerted and rest and min(r["risk_max"] for r in alerted) < max(rest):
        errors.append("accounts.parquet: alerted_1pct is not the top of risk_max among accounts with test edges")
    return errors


def validate_artifacts(dir: Path) -> list[str]:
    dir = Path(dir)
    errors: list[str] = []
    tables: dict[str, pa.Table] = {}
    for name, schema in SCHEMAS.items():
        table, errs = _load(dir / f"{name}.parquet", schema)
        errors += errs
        if table is not None:
            tables[name] = table
    errors += _check_metrics(dir / "metrics.json")

    tx = tables.get("transactions")
    if tx is None:
        return errors
    errors += _check_transactions(tx)
    for name in ("scores", "ring_edges", "patterns"):
        if name in tables:
            errors += _check_edge_refs(tx, tables[name], f"{name}.parquet")
    if "scores" in tables:
        errors += _check_enum(tables["scores"], "scores.parquet", "model", MODELS)
        errors += _check_in_test(tx, tables["scores"], "scores.parquet")
    if "ring_edges" in tables:
        errors += _check_in_test(tx, tables["ring_edges"], "ring_edges.parquet")
    if "scores" in tables and "accounts" in tables:
        errors += _check_flag_budgets(tx, tables["scores"], tables["accounts"])
    return errors
