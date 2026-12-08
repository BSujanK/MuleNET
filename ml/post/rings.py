"""Account alerts, connected components, and pattern-level recall."""

from __future__ import annotations

import duckdb
import pyarrow as pa

from .contract import ALERT_FRACTION, B_FRACTION


def _rank_accounts(db: duckdb.DuckDBPyConnection, table: str, window: str) -> None:
    db.execute(f"""
        CREATE TEMP TABLE {table} AS
        WITH touches AS (
            SELECT from_key AS acct_key, prob, flagged, is_laundering,
                   (from_key = to_key)::INT AS n_in, 1 AS n_out
            FROM {window}
            UNION ALL
            SELECT to_key, prob, flagged, is_laundering, 1, 0
            FROM {window} WHERE from_key <> to_key
        ), totals AS (
            SELECT acct_key, max(prob) AS risk_max, avg(prob)::FLOAT AS risk_mean,
                   sum(n_in)::INT AS n_in, sum(n_out)::INT AS n_out,
                   count(*) FILTER (WHERE flagged)::INT AS n_flagged,
                   max(is_laundering)::TINYINT AS label_touch,
                   max(is_laundering * n_out)::TINYINT AS label_sender
            FROM touches GROUP BY acct_key
        )
        SELECT *, row_number() OVER (ORDER BY risk_max DESC, acct_key ASC)
                  <= ceil(count(*) OVER () * ?) AS alerted_1pct
        FROM totals
    """, [ALERT_FRACTION])


class _Components:
    def __init__(self, keys: list[str]) -> None:
        self.parent = dict.fromkeys(keys)
        self.size = dict.fromkeys(keys, 1)

    def root(self, key: str) -> str:
        while self.parent[key] is not None:
            parent = self.parent[key]
            if self.parent[parent] is not None:
                self.parent[key] = self.parent[parent]
            key = parent
        return key

    def connect(self, a: str, b: str) -> None:
        a, b = self.root(a), self.root(b)
        if a == b:
            return
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]


def _build_rings(db: duckdb.DuckDBPyConnection) -> None:
    db.execute("""
        CREATE TEMP TABLE component_edges AS
        SELECT t.* FROM test_edges t
        JOIN ranked_accounts a ON a.acct_key = t.from_key AND a.alerted_1pct
        JOIN ranked_accounts b ON b.acct_key = t.to_key AND b.alerted_1pct
    """)
    alerted = [key for (key,) in db.execute("""
        SELECT acct_key FROM ranked_accounts WHERE alerted_1pct ORDER BY acct_key
    """).fetchall()]
    components = _Components(alerted)
    cursor = db.execute("SELECT from_key, to_key FROM component_edges")
    while batch := cursor.fetchmany(65536):
        for a, b in batch:
            components.connect(a, b)
    ids, members, ring_ids = {}, [], []
    for key in alerted:
        root = components.root(key)
        if components.size[root] >= 3:
            members.append(key)
            ring_ids.append(ids.setdefault(root, len(ids)))
    db.register("ring_members", pa.table({
        "acct_key": pa.array(members, type=pa.string()),
        "ring_id": pa.array(ring_ids, type=pa.int32()),
    }))
    db.execute("""
        CREATE TEMP TABLE accounts AS
        SELECT a.acct_key, a.risk_max, a.risk_mean, a.n_in, a.n_out, a.n_flagged,
               a.label_touch, a.label_sender, (p.acct_key IS NOT NULL)::TINYINT AS in_pattern,
               a.alerted_1pct, m.ring_id
        FROM ranked_accounts a LEFT JOIN ring_members m USING (acct_key)
        LEFT JOIN pattern_accounts p USING (acct_key)
    """)
    db.execute("""
        CREATE TEMP TABLE ring_edges AS
        SELECT m.ring_id, e.edge_id FROM component_edges e JOIN ring_members m ON m.acct_key = e.from_key
    """)
    db.execute("""
        CREATE TEMP TABLE rings AS
        WITH ring_summary AS (
            SELECT r.ring_id, count(*)::INT AS n_edges,
                   CASE WHEN bool_and(e.pay_cur = 'US Dollar') THEN sum(e.amount_paid) END AS total_amount_usd,
                   max(e.prob) AS max_risk, min(e.ts) AS first_ts, max(e.ts) AS last_ts
            FROM ring_edges r JOIN component_edges e USING (edge_id) GROUP BY r.ring_id
        ), ring_sizes AS (
            SELECT ring_id, count(*)::INT AS n_accounts FROM ring_members GROUP BY ring_id
        ), pattern_sizes AS (
            SELECT pattern_id, count(*) AS n_edges FROM patterns GROUP BY pattern_id
        ), intersections AS (
            SELECT r.ring_id, p.pattern_id, p.type, count(*) AS shared
            FROM ring_edges r JOIN patterns p USING (edge_id) GROUP BY r.ring_id, p.pattern_id, p.type
        ), best_match AS (
            SELECT i.ring_id, i.pattern_id, i.type, shared / (r.n_edges + p.n_edges - shared) AS overlap
            FROM intersections i JOIN ring_summary r USING (ring_id) JOIN pattern_sizes p USING (pattern_id)
            QUALIFY row_number() OVER (PARTITION BY i.ring_id ORDER BY overlap DESC, i.pattern_id) = 1
        )
        SELECT r.ring_id, a.n_accounts, r.n_edges, r.total_amount_usd, r.max_risk, r.first_ts, r.last_ts,
               o.pattern_id AS matched_pattern_id, o.type AS matched_type, coalesce(o.overlap, 0)::FLOAT AS overlap
        FROM ring_summary r JOIN ring_sizes a USING (ring_id) LEFT JOIN best_match o USING (ring_id)
    """)


def _recall(db: duckdb.DuckDBPyConnection, edges: str, accounts: str, tail: bool) -> dict:
    n_evaluable, caught_b = db.execute(f"""
        SELECT count(*), count(*) FILTER (WHERE caught) FROM (
            SELECT p.pattern_id, bool_or(e.flagged_b01) AS caught
            FROM patterns p JOIN {edges} e USING (edge_id) GROUP BY p.pattern_id
        )
    """).fetchone()
    caught_a = db.execute(f"""
        WITH endpoints AS (
            SELECT p.pattern_id, e.from_key AS acct_key FROM patterns p JOIN {edges} e USING (edge_id)
            UNION
            SELECT p.pattern_id, e.to_key AS acct_key FROM patterns p JOIN {edges} e USING (edge_id)
        )
        SELECT count(*) FROM (
            SELECT m.pattern_id FROM endpoints m JOIN {accounts} a USING (acct_key)
            GROUP BY m.pattern_id HAVING 2 * count(*) FILTER (WHERE a.alerted_1pct) >= count(*)
        )
    """).fetchone()[0]
    budget_a = db.execute(f"SELECT count(*) FROM {accounts} WHERE alerted_1pct").fetchone()[0]
    budget_b = db.execute(f"SELECT count(*) FROM {edges} WHERE flagged_b01").fetchall()[0][0]
    suffix = "" if tail else "_no_tail"
    results = {}
    for recipe, caught, budget, criterion in (
        ("A", caught_a, budget_a, "At least 50% of the pattern's test-window accounts are alerted"),
        ("B", caught_b, budget_b, "At least one of the pattern's test-window edges is in the top 0.1%"),
    ):
        results[recipe + suffix] = {
            "value": caught / n_evaluable if n_evaluable else 0.0, "n_caught": caught,
            "n_evaluable": n_evaluable, "budget": budget, "criterion": criterion, "tail_included": tail,
        }
    return results


def build_accounts_and_rings(db: duckdb.DuckDBPyConnection, model: str, n_patterns: int) -> dict:
    db.execute("""
        CREATE TEMP TABLE test_edges AS
        SELECT t.edge_id, t.ts, t.from_bank || ':' || t.from_acct AS from_key,
               t.to_bank || ':' || t.to_acct AS to_key,
               t.amount_paid, t.pay_cur, t.is_laundering, t.in_tail, s.prob, s.flagged, s.flagged_b01
        FROM transactions t JOIN scores s USING (edge_id)
        WHERE s.model = ?
    """, [model])
    _rank_accounts(db, "ranked_accounts", "test_edges")
    _build_rings(db)
    precision = db.execute("""
        SELECT coalesce(avg(label_touch), 0) FROM accounts WHERE alerted_1pct
    """).fetchone()[0]
    db.execute("""
        CREATE TEMP TABLE main_edges AS
        SELECT * EXCLUDE (flagged_b01),
               row_number() OVER (ORDER BY prob DESC, edge_id ASC) <= ceil(count(*) OVER () * ?) AS flagged_b01
        FROM test_edges WHERE NOT in_tail
    """, [B_FRACTION])
    _rank_accounts(db, "main_accounts", "main_edges")
    return {
        **_recall(db, "test_edges", "ranked_accounts", True),
        **_recall(db, "main_edges", "main_accounts", False),
        "account_precision_at_1pct": precision, "n_patterns_total": n_patterns,
    }
