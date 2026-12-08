"""Query immutable Parquet artifacts through a read-only DuckDB catalog."""

import base64
import binascii
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import duckdb

from ml.post.contract import SCHEMAS


class InvalidCursor(ValueError):
    pass


def decode_cursor(token: str, scope: str, rank_type: type, key_type: type) -> tuple:
    try:
        raw = base64.b64decode(token + "=" * (-len(token) % 4), altchars=b"-_", validate=True)
        query, rank, key = json.loads(raw)
        if query != scope or type(rank) is not rank_type or type(key) is not key_type:
            raise ValueError
        if rank_type is float and not math.isfinite(rank):
            raise ValueError
        for value in (rank, key):
            if type(value) is int and not -(2**63) <= value < 2**63:
                raise ValueError
    except (ValueError, TypeError, binascii.Error, RecursionError) as exc:
        raise InvalidCursor("Cursor is invalid for this list, filter or sort.") from exc
    return rank, key


class Store:
    def __init__(self, connection: duckdb.DuckDBPyConnection, artifact_dir: Path):
        self.connection = connection
        self.lock = Lock()
        for name in SCHEMAS:
            path = (artifact_dir / f"{name}.parquet").as_posix().replace("'", "''")
            connection.execute(f"CREATE TEMP VIEW {name} AS SELECT * FROM read_parquet('{path}')")

    @classmethod
    @contextmanager
    def open(cls, artifact_dir: Path) -> Iterator["Store"]:
        # DuckDB requires an on-disk catalog for READ_ONLY. Only its empty catalog
        # lives in the temporary directory; Parquet is queried in place.
        with TemporaryDirectory(prefix="mulenet-") as directory:
            catalog = str(Path(directory) / "catalog.duckdb")
            duckdb.connect(catalog).close()
            with duckdb.connect(catalog, read_only=True, config={"threads": 2}) as connection:
                yield cls(connection, artifact_dir)

    def rows(self, sql: str, params=()) -> list[dict]:
        with self.lock:
            result = self.connection.execute(sql, params)
            columns = [column[0] for column in result.description]
            return [dict(zip(columns, row, strict=True)) for row in result.fetchall()]

    def page(
        self, query: str, params: list, *, sort: str, key: str, limit: int,
        cursor: str | None, rank_type: type = float, key_type: type = int,
    ) -> dict:
        # SQL identifiers are supplied exclusively by callers from fixed choices.
        scope = sha256(json.dumps([query, params, sort, key]).encode()).hexdigest()[:16]
        sql = f"SELECT * FROM ({query}) AS items"
        if cursor is not None:
            rank, last_key = decode_cursor(cursor, scope, rank_type, key_type)
            sql += f" WHERE ({sort} < ? OR ({sort} = ? AND {key} > ?))"
            params = [*params, rank, rank, last_key]
        rows = self.rows(f"{sql} ORDER BY {sort} DESC, {key} ASC LIMIT ?", [*params, limit + 1])
        next_cursor = None
        if len(rows) > limit:
            rows.pop()
            last = rows[-1]
            payload = json.dumps([scope, last[sort], last[key]], separators=(",", ":"))
            next_cursor = base64.urlsafe_b64encode(payload.encode()).decode().rstrip("=")
        return {"items": rows, "next_cursor": next_cursor}
