"""Merge trainer exports into validated dashboard artifacts."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from .contract import SCHEMAS, SCHEMA_VERSION, validate_artifacts
from .rings import build_accounts_and_rings
from .runs import ENSEMBLE, analyze_runs, discover_runs
from .transactions import load_patterns, load_transactions

PUBLISHED = {
    "mega_pna": {"f1_mean": 74.01, "f1_std": 1.55, "source": "MEGA TMLR (arXiv 2412.00241) Table 16"},
    "multi_pna_eu": {
        "f1_mean": 68.16, "f1_std": 2.65, "source": "Multi-GNN AAAI 2024 (arXiv 2306.11586) Table 2",
    },
}


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_tables(db: duckdb.DuckDBPyConnection, out: Path) -> None:
    for name, schema in SCHEMAS.items():
        rows = db.sql(f"SELECT {', '.join(schema.names)} FROM {name}").to_arrow_reader(65536)
        with rows, pq.ParquetWriter(out / f"{name}.parquet", schema) as writer:
            for batch in rows:
                writer.write_batch(batch.cast(schema))


def build(runs: Path, raw: Path, patterns: Path, cache: Path, out: Path) -> None:
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    run_exports, manifest = discover_runs(runs)
    with TemporaryDirectory(prefix="post-", dir=out.parent) as tmp:
        work = Path(tmp)
        staging = work / "artifacts"
        staging.mkdir()
        manifest_path = work / "runs_manifest.json"
        try:
            with duckdb.connect(str(work / "build.duckdb"), config={
                "memory_limit": "1GB", "threads": "2",
            }) as db:
                logging.info("Loading transactions and the trainer's edge map")
                cutoff = load_transactions(db, raw, cache)
                models = analyze_runs(db, run_exports)
                default_model = next(name for name in (ENSEMBLE, "mega_pna", "multi_pna_eu") if name in models)
                n_patterns = load_patterns(db, patterns)
                rings = build_accounts_and_rings(db, default_model, n_patterns)
                _write_tables(db, staging)
        finally:
            _write_json(manifest_path, {"runs": manifest})
            manifest_path.replace(out.parent / manifest_path.name)

        _write_json(staging / "metrics.json", {
            "schema_version": SCHEMA_VERSION, "default_model": default_model, "tail_cutoff_ts": cutoff,
            "models": models, "rings": rings, "published": PUBLISHED,
        })
        logging.info("Validating the dashboard artifacts")
        errors = validate_artifacts(staging)
        if errors:
            raise ValueError("\n".join(errors))
        out.mkdir(exist_ok=True)
        for artifact in sorted(staging.iterdir()):
            artifact.replace(out / artifact.name)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "raw", "patterns", "cache", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        build(**vars(args))
    except (ValueError, OSError, duckdb.Error, pa.ArrowException) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
