"""Append-only case store for early rings, kept in a local SQLite file.

A case is the fold of its ring's events: the status and label are the latest ones set, and the
assignee is the note of the latest `assign` event.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
import sqlite3

from ml.early.contract import CASE_ACTIONS, CASE_LABELS, CASE_STATUSES


def _choices(values: tuple[str, ...]) -> str:
    return ", ".join(f"'{value}'" for value in values)


SCHEMA = f"""
CREATE TABLE IF NOT EXISTS case_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ring_id INTEGER NOT NULL,
    at TEXT NOT NULL,
    analyst TEXT NOT NULL CHECK (length(analyst) BETWEEN 1 AND 64),
    action TEXT NOT NULL CHECK (action IN ({_choices(CASE_ACTIONS)})),
    status TEXT CHECK (status IN ({_choices(CASE_STATUSES)})),
    label TEXT CHECK (label IN ({_choices(CASE_LABELS)})),
    note TEXT CHECK (length(note) <= 2000)
);
CREATE INDEX IF NOT EXISTS case_events_by_ring ON case_events (ring_id, id);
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

    def case(self, ring_id: int) -> dict:
        with self._connect() as connection:
            return self._case(connection, ring_id)

    def append(self, ring_id: int, *, analyst: str, action: str, status: str | None,
               label: str | None, note: str | None) -> dict:
        at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO case_events (ring_id, at, analyst, action, status, label, note) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                [ring_id, at, analyst, action, status, label, note],
            )
            return self._case(connection, ring_id)

    def statuses(self) -> dict[int, str]:
        with self._connect() as connection:
            rows = connection.execute("""
                SELECT ring_id, status FROM case_events
                WHERE id IN (SELECT max(id) FROM case_events WHERE status IS NOT NULL GROUP BY ring_id)
            """).fetchall()
        return {row["ring_id"]: row["status"] for row in rows}

    @staticmethod
    def _case(connection: sqlite3.Connection, ring_id: int) -> dict:
        events = connection.execute(
            f"SELECT {COLUMNS} FROM case_events WHERE ring_id = ? ORDER BY id", [ring_id],
        ).fetchall()
        return fold(ring_id, events)
