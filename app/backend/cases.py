"""Append-only case store for early rings, kept in a local SQLite file.

A case is the fold of its ring's events: the status and label are the latest ones set, and the
assignee is the note of the latest `assign` event. Events are keyed by `ring_key`, a hash of the
ring's edges, because ring ids are renumbered on every rebuild of the early artifacts.
"""

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
import hashlib
from pathlib import Path
import sqlite3

from ml.early.contract import CASE_ACTIONS, CASE_LABELS, CASE_STATUSES


class CaseStoreError(Exception):
    pass


def ring_key(edge_ids: Iterable[int]) -> str:
    return hashlib.sha256(",".join(map(str, sorted(edge_ids))).encode()).hexdigest()[:16]


def _choices(values: tuple[str, ...]) -> str:
    return ", ".join(f"'{value}'" for value in values)


SCHEMA = f"""
CREATE TABLE IF NOT EXISTS case_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ring_id INTEGER NOT NULL,
    ring_key TEXT NOT NULL,
    at TEXT NOT NULL,
    analyst TEXT NOT NULL CHECK (length(analyst) BETWEEN 1 AND 64),
    action TEXT NOT NULL CHECK (action IN ({_choices(CASE_ACTIONS)})),
    status TEXT CHECK (status IN ({_choices(CASE_STATUSES)})),
    label TEXT CHECK (label IN ({_choices(CASE_LABELS)})),
    note TEXT CHECK (length(note) <= 2000)
);
CREATE INDEX IF NOT EXISTS case_events_by_key ON case_events (ring_key, id);
CREATE TRIGGER IF NOT EXISTS case_events_no_update BEFORE UPDATE ON case_events
BEGIN SELECT RAISE(ABORT, 'case events are append-only'); END;
CREATE TRIGGER IF NOT EXISTS case_events_no_delete BEFORE DELETE ON case_events
BEGIN SELECT RAISE(ABORT, 'case events are append-only'); END;
"""
COLUMNS = "id, at, analyst, action, status, label, note"


def fold(ring_id: int, events: list[dict]) -> dict:
    case = {"ring_id": ring_id, "status": "new", "assignee": None, "label": None, "events": events}
    for event in events:
        if event["status"] is not None:
            case["status"] = event["status"]
        if event["label"] is not None:
            case["label"] = event["label"]
        if event["action"] == "assign":
            case["assignee"] = event["note"]
    return case


class CaseStore:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(case_events)")}
            if columns and "ring_key" not in columns:
                raise CaseStoreError(
                    f"{path} was written by an older version and has no ring_key column. "
                    "Move it aside to start a new case history."
                )
            connection.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        # FastAPI runs sync routes in a thread pool, so each call gets its own connection.
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = lambda cursor, row: {
            column[0]: value for column, value in zip(cursor.description, row, strict=True)
        }
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def case(self, ring_id: int, ring_key: str) -> dict:
        with self._connect() as connection:
            return self._case(connection, ring_id, ring_key)

    def append(self, ring_id: int, ring_key: str, *, analyst: str, action: str, status: str | None,
               label: str | None, note: str | None) -> dict:
        at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO case_events (ring_id, ring_key, at, analyst, action, status, label, note) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [ring_id, ring_key, at, analyst, action, status, label, note],
            )
            return self._case(connection, ring_id, ring_key)

    def statuses(self) -> dict[str, str]:
        with self._connect() as connection:
            rows = connection.execute("""
                SELECT ring_key, status FROM case_events
                WHERE id IN (SELECT max(id) FROM case_events WHERE status IS NOT NULL GROUP BY ring_key)
            """).fetchall()
        return {row["ring_key"]: row["status"] for row in rows}

    @staticmethod
    def _case(connection: sqlite3.Connection, ring_id: int, ring_key: str) -> dict:
        events = connection.execute(
            f"SELECT {COLUMNS} FROM case_events WHERE ring_key = ? ORDER BY id", [ring_key],
        ).fetchall()
        return fold(ring_id, events)
