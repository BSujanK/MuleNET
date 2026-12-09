"""Import the raw transactions and join pattern rows to edge IDs."""

from __future__ import annotations

import csv
import logging
from datetime import timedelta
from pathlib import Path
from statistics import median

import duckdb
import pyarrow as pa

RAW_HEADER = (
    "Timestamp", "From Bank", "Account", "To Bank", "Account",
    "Amount Received", "Receiving Currency", "Amount Paid", "Payment Currency",
    "Payment Format", "Is Laundering",
)
PATTERN_COLUMNS = ("raw_ts", "from_bank", "from_acct", "to_bank", "to_acct", "raw_paid", "pay_cur")
PATTERN_POSITIONS = (0, 1, 2, 3, 4, 7, 8)
BEGIN = "BEGIN LAUNDERING ATTEMPT - "
END = "END LAUNDERING ATTEMPT"


def load_transactions(db: duckdb.DuckDBPyConnection, raw: Path, cache: Path) -> int:
    with raw.open(encoding="utf-8-sig", newline="") as src:
        if tuple(next(csv.reader(src), ())) != RAW_HEADER:
            raise ValueError(f"{raw}: unexpected transaction CSV header")

    # A serial scan preserves the trainer's zero-based CSV record positions.
    db.execute("""
        CREATE TABLE raw_rows AS
        SELECT row_number() OVER () - 1 AS raw_row, *,
               epoch(CAST(raw_ts AS TIMESTAMP))::BIGINT AS ts
        FROM read_csv(?, header = true, auto_detect = false, delim = ',',
                      quote = '"', escape = '"', parallel = false, columns = {
                          'raw_ts': 'VARCHAR', 'from_bank': 'VARCHAR', 'from_acct': 'VARCHAR',
                          'to_bank': 'VARCHAR', 'to_acct': 'VARCHAR', 'amount_recv': 'DOUBLE',
                          'recv_cur': 'VARCHAR', 'raw_paid': 'VARCHAR', 'pay_cur': 'VARCHAR',
                          'pay_format': 'VARCHAR', 'is_laundering': 'TINYINT'
                      })
    """, [str(raw)])
    n_raw, n_bad = db.execute("""
        SELECT count(*), count(*) FILTER (WHERE is_laundering IS NULL OR is_laundering NOT IN (0, 1))
        FROM raw_rows
    """).fetchall()[0]
    if not n_raw or n_bad:
        raise ValueError(f"{raw}: expected nonempty transactions with binary Is Laundering labels")

    db.read_parquet(str(cache / "edge_map.parquet")).create_view("edge_map")
    db.read_parquet(str(cache / "split_ids.parquet")).create_view("split_ids")
    n_map, n_ids, n_rows, first, last = db.execute("""
        SELECT count(*), count(DISTINCT EdgeID), count(DISTINCT raw_row), min(raw_row), max(raw_row)
        FROM edge_map
    """).fetchone()
    if (n_map, n_ids, n_rows, first, last) != (n_raw, n_raw, n_raw, 0, n_raw - 1):
        raise ValueError(f"{cache / 'edge_map.parquet'}: expected one edge ID per raw row")
    n_split, n_ids, n_valid = db.execute("""
        SELECT count(*), count(DISTINCT edge_id), count(*) FILTER (WHERE split IN ('train','val','test'))
        FROM split_ids
    """).fetchone()
    if (n_split, n_ids, n_valid) != (n_raw, n_raw, n_raw):
        raise ValueError(f"{cache / 'split_ids.parquet'}: expected one valid split per edge ID")

    daily = dict(db.execute("""
        SELECT CAST(CAST(raw_ts AS TIMESTAMP) AS DATE) AS day, count(*) AS n
        FROM raw_rows GROUP BY day ORDER BY day
    """).fetchall())
    min_count = median(daily.values()) * 0.01
    day = max(daily, key=daily.get) + timedelta(days=1)
    while daily.get(day, 0) >= min_count:
        day += timedelta(days=1)
    cutoff = db.execute("SELECT epoch(?::DATE)::BIGINT", [day]).fetchone()[0]

    db.execute("""
        CREATE TABLE transactions AS
        SELECT m.EdgeID AS edge_id, r.ts, r.from_acct, r.from_bank, r.to_acct, r.to_bank,
               r.raw_paid::DOUBLE AS amount_paid, r.pay_cur, r.amount_recv, r.recv_cur,
               r.pay_format, r.is_laundering, s.split, r.ts >= ? AS in_tail
        FROM raw_rows r JOIN edge_map m USING (raw_row) JOIN split_ids s ON s.edge_id = m.EdgeID
    """, [cutoff])
    n_joined, tail_rows, tail_positives = db.execute("""
        SELECT count(*), count(*) FILTER (WHERE in_tail),
               count(*) FILTER (WHERE in_tail AND is_laundering = 1)
        FROM transactions
    """).fetchone()
    if n_joined != n_raw:
        raise ValueError(f"{cache / 'split_ids.parquet'}: edge IDs do not match edge_map")
    for split, rows, positives in db.execute("""
        SELECT split, count(*), count(*) FILTER (WHERE is_laundering = 1) FROM transactions GROUP BY split ORDER BY split
    """).fetchall():
        logging.info("%s: %d rows, %d laundering", split, rows, positives)
    logging.info("Tail starts at %s 00:00 UTC: %d rows, %d positives", day, tail_rows, tail_positives)
    return cutoff


def _read_patterns(path: Path) -> tuple[int, pa.Table]:
    count = 0
    pattern_type = None
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as src:
        for line_no, record in enumerate(src, 1):
            line = record.strip()
            if not line:
                continue
            if line.startswith(BEGIN) and pattern_type is None:
                pattern_type = line[len(BEGIN):].split(":", 1)[0].strip()
                if not pattern_type:
                    raise ValueError(f"{path}:{line_no}: missing pattern type")
                count += 1
            elif (line == END or line.startswith(END + " - ")) and pattern_type is not None:
                pattern_type = None
            elif pattern_type is not None and not line.startswith("BEGIN LAUNDERING ATTEMPT"):
                fields = next(csv.reader([line]))
                if len(fields) <= max(PATTERN_POSITIONS):
                    raise ValueError(f"{path}:{line_no}: incomplete pattern transaction")
                rows.append((line_no, count - 1, pattern_type, *(fields[i] for i in PATTERN_POSITIONS)))
            else:
                raise ValueError(f"{path}:{line_no}: unexpected pattern block line")
    if pattern_type is not None:
        raise ValueError(f"{path}: unterminated pattern block")
    fields = [("line_no", pa.int64()), ("pattern_id", pa.int32()), ("type", pa.string())]
    fields.extend((name, pa.string()) for name in PATTERN_COLUMNS)
    columns = zip(*rows) if rows else [()] * len(fields)
    table = pa.Table.from_arrays(
        [pa.array(column, type=typ) for column, (_, typ) in zip(columns, fields)],
        schema=pa.schema(fields),
    )
    return count, table


def load_patterns(db: duckdb.DuckDBPyConnection, path: Path) -> int:
    count, rows = _read_patterns(path)
    db.register("pattern_rows", rows)
    join_keys = ", ".join(PATTERN_COLUMNS)
    db.execute(f"""
        CREATE TEMP TABLE pattern_matches AS
        SELECT p.line_no, p.pattern_id, p.type, min(m.EdgeID) AS edge_id, count(m.EdgeID) AS matches
        FROM pattern_rows p LEFT JOIN raw_rows r USING ({join_keys})
        LEFT JOIN edge_map m USING (raw_row)
        GROUP BY p.line_no, p.pattern_id, p.type
    """)
    unmatched, ambiguous = db.execute("""
        SELECT count(*) FILTER (WHERE matches = 0), count(*) FILTER (WHERE matches > 1)
        FROM pattern_matches
    """).fetchone()
    logging.info("Patterns: %d blocks, %d unmatched rows, %d ambiguous rows", count, unmatched, ambiguous)
    db.execute("""
        CREATE TEMP TABLE patterns AS
        SELECT DISTINCT pattern_id, type, edge_id FROM pattern_matches WHERE matches = 1
    """)
    db.execute("""
        CREATE TEMP TABLE pattern_accounts AS
        SELECT from_bank || ':' || from_acct AS acct_key FROM pattern_rows
        UNION
        SELECT to_bank || ':' || to_acct FROM pattern_rows
    """)
    db.unregister("pattern_rows")
    db.execute("DROP TABLE pattern_matches")
    db.execute("DROP TABLE raw_rows")
    return count
