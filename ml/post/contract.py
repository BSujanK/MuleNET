"""Artifact contract: schemas for the merged artifacts and a validator (design section 3.2)."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

SPLITS = ("train", "val", "test")
MODELS = ("multi_pna_eu", "mega_pna", "mega_pna_ens")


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

_NUM = (int, float)
_NUM_OR_NULL = (int, float, type(None))

METRICS_KEYS: dict[str, dict] = {
    "models": {
        "seeds": (list,),
        "f1_mean": _NUM,
        "f1_std": _NUM,
        "pr_auc_mean": _NUM,
        "precision_mean": _NUM,
        "recall_mean": _NUM,
        "threshold": _NUM,
        "threshold_source": (str,),
        "f1_no_tail": _NUM,
        "ring_recall_A": _NUM_OR_NULL,
        "ring_recall_B": _NUM_OR_NULL,
    },
    "published": {
        "f1_mean": _NUM,
        "f1_std": _NUM,
    },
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


def _check_block(label: str, obj: object, spec: dict) -> list[str]:
    if not isinstance(obj, dict):
        return [f"metrics.json: '{label}' must be an object"]
    errors = []
    for key, types in spec.items():
        if key not in obj:
            errors.append(f"metrics.json: '{label}' is missing key '{key}'")
        elif not isinstance(obj[key], types) or isinstance(obj[key], bool):
            errors.append(f"metrics.json: '{label}.{key}' has wrong type {type(obj[key]).__name__}")
    for key in obj:
        if key not in spec:
            errors.append(f"metrics.json: '{label}' has unexpected key '{key}'")
    return errors


def _check_metrics(path: Path) -> list[str]:
    if not path.is_file():
        return ["metrics.json: file is missing"]
    try:
        metrics = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"metrics.json: invalid JSON ({exc})"]
    if not isinstance(metrics, dict):
        return ["metrics.json: top level must be an object"]

    errors = []
    for section in METRICS_KEYS:
        if not isinstance(metrics.get(section), dict) or not metrics[section]:
            errors.append(f"metrics.json: '{section}' must be a non-empty object")
    for key in metrics:
        if key not in METRICS_KEYS:
            errors.append(f"metrics.json: unexpected top-level key '{key}'")
    if errors:
        return errors

    for section, spec in METRICS_KEYS.items():
        for model, block in metrics[section].items():
            label = f"{section}.{model}"
            if model not in MODELS:
                errors.append(f"metrics.json: '{label}' is not one of {list(MODELS)}")
            errors += _check_block(label, block, spec)
            if section == "models" and isinstance(block, dict):
                if block.get("threshold_source") != "val":
                    errors.append(f"metrics.json: '{label}.threshold_source' must be 'val'")
                seeds = block.get("seeds")
                if isinstance(seeds, list) and (not seeds or not all(type(s) is int for s in seeds)):
                    errors.append(f"metrics.json: '{label}.seeds' must be a non-empty list of integers")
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
    return errors
