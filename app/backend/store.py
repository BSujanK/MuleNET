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

from ml.early.contract import EARLY_SCHEMAS, has_early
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
        self.early = has_early(artifact_dir)
        for name in (*SCHEMAS, *(EARLY_SCHEMAS if self.early else ())):
            path = (artifact_dir / f"{name}.parquet").as_posix().replace("'", "''")
            connection.execute(f"CREATE TEMP VIEW {name} AS SELECT * FROM read_parquet('{path}')")
        if self.early:
            self._create_usd_view()

    def _create_usd_view(self) -> None:
        """`edge_usd` gives each transfer's USD-equivalent: its paid amount times the median
        recv/paid ratio of its currency's train-day transfers received in US dollars. Currencies without
        such transfers have no rate, so their transfers get NULL."""
        self.connection.execute("""
            CREATE TEMP TABLE usd_rates AS
            SELECT pay_cur AS currency, median(amount_recv / amount_paid)::DOUBLE AS rate
            FROM transactions
            WHERE recv_cur = 'US Dollar' AND pay_cur <> 'US Dollar' AND amount_paid > 0 AND split = 'train'
            GROUP BY pay_cur
            UNION ALL SELECT 'US Dollar', 1.0::DOUBLE
        """)
        self.connection.execute("""
            CREATE TEMP VIEW edge_usd AS
            SELECT t.edge_id, t.amount_paid * r.rate AS usd
            FROM transactions t LEFT JOIN usd_rates r ON r.currency = t.pay_cur
        """)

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
        scope_params: list | None = None,
    ) -> dict:
        # SQL identifiers are supplied exclusively by callers from fixed choices. A cursor is bound to
        # the query and scope_params (default: params), so params that change between pages without
        # changing the list's meaning can be left out of it.
        scope = sha256(json.dumps([query, params if scope_params is None else scope_params,
                                   sort, key]).encode()).hexdigest()[:16]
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
