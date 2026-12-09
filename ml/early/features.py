"""Causal per-transfer features.

Each transfer sees itself and the transfers of earlier minutes. AMLworld timestamps are whole minutes and do not order
transfers within a minute, so other transfers of the same minute are left out. `same_minute=True` keeps them, as an
ablation.
"""

from __future__ import annotations

import duckdb

WINDOWS = {"6h": 6 * 3600, "24h": 24 * 3600, "72h": 72 * 3600}
MOTIF_WINDOW = 72 * 3600
HUB_DEGREE = 1000
ROLES = {"s": "Sender", "r": "Receiver"}
ACCOUNT_STATS = {
    "n_out": "transfers sent",
    "n_in": "transfers received",
    "usd_out": "USD sent",
    "usd_in": "USD received",
    "fanout": "distinct recipients",
    "fanin": "distinct senders",
    "pass": "USD sent per USD received",
}
CATEGORICAL = ("pay_format", "pay_cur")


def load_transfers(db: duckdb.DuckDBPyConnection, transactions_path: str) -> None:
    """Create `tx` with account keys, USD-equivalent amounts and hubs; rates and hubs come from the train days."""
    db.execute("""
        CREATE OR REPLACE TABLE tx AS
        SELECT edge_id, ts, from_bank || ':' || from_acct AS u, to_bank || ':' || to_acct AS v,
               amount_paid, pay_cur, recv_cur, pay_format, is_laundering, split, in_tail
        FROM read_parquet(?)
    """, [transactions_path])
    db.execute("""
        CREATE OR REPLACE TABLE rates AS
        SELECT pay_cur AS cur, median(amount_recv / amount_paid) AS usd_rate
        FROM read_parquet(?)
        WHERE recv_cur = 'US Dollar' AND pay_cur <> 'US Dollar' AND amount_paid > 0 AND split = 'train'
        GROUP BY 1
        UNION ALL SELECT 'US Dollar', 1.0
    """, [transactions_path])
    missing = db.execute("""
        SELECT DISTINCT pay_cur FROM tx ANTI JOIN rates ON tx.pay_cur = rates.cur
    """).fetchall()
    if missing:
        raise ValueError(f"no USD rate for currencies {sorted(m[0] for m in missing)}")
    db.execute("""
        CREATE OR REPLACE TABLE tx AS
        SELECT tx.*, tx.amount_paid * r.usd_rate AS usd
        FROM tx JOIN rates r ON tx.pay_cur = r.cur
    """)
    db.execute("""
        CREATE OR REPLACE TABLE hubs AS
        SELECT acct FROM (SELECT u AS acct FROM tx WHERE split = 'train'
                          UNION ALL SELECT v FROM tx WHERE split = 'train')
        GROUP BY acct HAVING count(*) > ?
    """, [HUB_DEGREE])


def _account_features(db: duckdb.DuckDBPyConnection, same_minute: bool) -> None:
    """Per-account statistics over trailing windows, evaluated at every transfer an account takes part in."""
    db.execute("""
        CREATE OR REPLACE TABLE ev AS
        SELECT edge_id, ts, u AS acct, v AS other, 1 AS out, usd FROM tx
        UNION ALL
        SELECT edge_id, ts, v, u, 0, usd FROM tx
    """)
    # Strict mode counts earlier minutes through the window and adds the transfer's own part by hand. DuckDB 2.0.1
    # crashes on EXCLUDE TIES over the full data, so the frames end at 1 PRECEDING instead.
    end = "CURRENT ROW" if same_minute else "1 PRECEDING"
    own_out, own_in = ("0", "0") if same_minute else ("out", "(1 - out)")
    windows = [f"w{name} AS (PARTITION BY acct ORDER BY ts RANGE BETWEEN {seconds} PRECEDING AND {end})"
               for name, seconds in WINDOWS.items()]
    if not same_minute:
        windows += [f"seen{name} AS (PARTITION BY acct, out, other ORDER BY ts "
                    f"RANGE BETWEEN {seconds} PRECEDING AND 1 PRECEDING)" for name, seconds in WINDOWS.items()]
    stats = []
    for name in WINDOWS:
        first_out = "" if same_minute else f" + (out = 1 AND max(ts) OVER seen{name} IS NULL)::INT"
        first_in = "" if same_minute else f" + (out = 0 AND max(ts) OVER seen{name} IS NULL)::INT"
        stats += [
            f"count(*) FILTER (WHERE out = 1) OVER w{name} + {own_out} AS n_out_{name}",
            f"count(*) FILTER (WHERE out = 0) OVER w{name} + {own_in} AS n_in_{name}",
            f"coalesce(sum(usd) FILTER (WHERE out = 1) OVER w{name}, 0) + usd * {own_out} AS usd_out_{name}",
            f"coalesce(sum(usd) FILTER (WHERE out = 0) OVER w{name}, 0) + usd * {own_in} AS usd_in_{name}",
            f"count(DISTINCT CASE WHEN out = 1 THEN other END) OVER w{name}{first_out} AS fanout_{name}",
            f"count(DISTINCT CASE WHEN out = 0 THEN other END) OVER w{name}{first_in} AS fanin_{name}",
        ]
    prev = "CURRENT ROW EXCLUDE CURRENT ROW" if same_minute else "1 PRECEDING"
    db.execute(f"""
        CREATE OR REPLACE TABLE acct_feat AS
        SELECT edge_id, out,
               {', '.join(stats)},
               (ts - max(CASE WHEN out = 0 THEN ts END) OVER prev) / 3600.0 AS since_in_h
        FROM ev
        WINDOW {', '.join(windows)},
               prev AS (PARTITION BY acct ORDER BY ts RANGE BETWEEN {MOTIF_WINDOW} PRECEDING AND {prev})
    """)
    db.execute("DROP TABLE ev")


def _pair_features(db: duckdb.DuckDBPyConnection, same_minute: bool) -> None:
    """Pair history and reciprocal transfers."""
    upper = "a.ts" if same_minute else "a.ts - 1"
    pair_end = "CURRENT ROW) - 1" if same_minute else "1 PRECEDING)"
    db.execute(f"""
        CREATE OR REPLACE TABLE pair_feat AS
        SELECT a.edge_id,
               a.pair_72h,
               count(b.edge_id) AS recip_72h
        FROM (SELECT edge_id, u, v, ts,
                     count(*) OVER (PARTITION BY u, v ORDER BY ts
                                    RANGE BETWEEN {MOTIF_WINDOW} PRECEDING AND {pair_end} AS pair_72h
              FROM tx) a
        LEFT JOIN tx b ON b.u = a.v AND b.v = a.u AND b.ts BETWEEN a.ts - {MOTIF_WINDOW} AND {upper}
        GROUP BY a.edge_id, a.pair_72h
    """)


def _motif_features(db: duckdb.DuckDBPyConnection, same_minute: bool) -> None:
    """Three-account cycle closure and scatter-gather counts over non-hub accounts.

    For a transfer u -> v at time t, with every other leg inside [t - 72 h, t), or [t - 72 h, t] with same_minute:
    cycle3: distinct w with v -> w and w -> u, so this transfer closes u -> v -> w -> u.
    sg_peers: distinct w' != u with s -> u, s -> w' and w' -> v for some source s, so v is gathering money that s
    scattered through u and w'.
    Transfers that touch a hub get NULL for both.
    """
    upper = "a.ts" if same_minute else "a.ts - 1"
    db.execute("""
        CREATE OR REPLACE TABLE small AS
        SELECT edge_id, ts, u, v FROM tx
        WHERE u NOT IN (SELECT acct FROM hubs) AND v NOT IN (SELECT acct FROM hubs)
    """)
    db.execute(f"""
        CREATE OR REPLACE TABLE cyc AS
        SELECT a.edge_id, count(DISTINCT b.v) AS cycle3_72h
        FROM small a
        JOIN small b ON b.u = a.v AND b.v <> a.u AND b.ts BETWEEN a.ts - {MOTIF_WINDOW} AND {upper}
        JOIN small c ON c.u = b.v AND c.v = a.u AND c.ts BETWEEN a.ts - {MOTIF_WINDOW} AND {upper}
        GROUP BY a.edge_id
    """)
    db.execute(f"""
        CREATE OR REPLACE TABLE sg AS
        SELECT a.edge_id, count(DISTINCT c.v) AS sg_peers_72h
        FROM small a
        JOIN small b ON b.v = a.u AND b.ts BETWEEN a.ts - {MOTIF_WINDOW} AND {upper}
        JOIN small c ON c.u = b.u AND c.v <> a.u AND c.v <> a.v AND c.ts BETWEEN a.ts - {MOTIF_WINDOW} AND {upper}
        JOIN small d ON d.u = c.v AND d.v = a.v AND d.ts BETWEEN a.ts - {MOTIF_WINDOW} AND {upper}
        GROUP BY a.edge_id
    """)


def build_features(db: duckdb.DuckDBPyConnection, same_minute: bool = False) -> list[str]:
    """Create table `feat` (edge_id, label, split, in_tail, ts, features...) from table `tx`; return feature names."""
    _account_features(db, same_minute)
    _pair_features(db, same_minute)
    _motif_features(db, same_minute)
    names: list[str] = []
    cols: list[str] = []
    for role, out in (("s", 1), ("r", 0)):
        alias = f"{role}f"
        for window in WINDOWS:
            for stat in ("n_out", "n_in", "usd_out", "usd_in", "fanout", "fanin"):
                cols.append(f"{alias}.{stat}_{window}::FLOAT AS {role}_{stat}_{window}")
                names.append(f"{role}_{stat}_{window}")
            cols.append(f"({alias}.usd_out_{window} / ({alias}.usd_in_{window} + 1))::FLOAT AS {role}_pass_{window}")
            names.append(f"{role}_pass_{window}")
        for stat in ("since_in_h",):
            cols.append(f"{alias}.{stat}::FLOAT AS {role}_{stat}")
            names.append(f"{role}_{stat}")
    edge_cols = {
        "log_usd": "ln(1 + t.usd)::FLOAT",
        "same_cur": "(t.pay_cur = t.recv_cur)::FLOAT",
        "self_bank": "(split_part(t.u, ':', 1) = split_part(t.v, ':', 1))::FLOAT",
        "pair_72h": "p.pair_72h::FLOAT",
        "recip_72h": "p.recip_72h::FLOAT",
        "cycle3_72h": "CASE WHEN hub THEN NULL ELSE coalesce(c.cycle3_72h, 0) END::FLOAT",
        "sg_peers_72h": "CASE WHEN hub THEN NULL ELSE coalesce(g.sg_peers_72h, 0) END::FLOAT",
        "pay_format": "t.pay_format",
        "pay_cur": "t.pay_cur",
    }
    cols += [f"{expr} AS {name}" for name, expr in edge_cols.items()]
    names += list(edge_cols)
    db.execute(f"""
        CREATE OR REPLACE TABLE feat AS
        SELECT t.edge_id, t.is_laundering AS label, t.split, t.in_tail, t.ts, {', '.join(cols)}
        FROM (SELECT tx.*, (u IN (SELECT acct FROM hubs) OR v IN (SELECT acct FROM hubs)) AS hub FROM tx) t
        JOIN acct_feat sf ON sf.edge_id = t.edge_id AND sf.out = 1
        JOIN acct_feat rf ON rf.edge_id = t.edge_id AND rf.out = 0
        JOIN pair_feat p ON p.edge_id = t.edge_id
        LEFT JOIN cyc c ON c.edge_id = t.edge_id
        LEFT JOIN sg g ON g.edge_id = t.edge_id
        ORDER BY t.edge_id
    """)
    for table in ("acct_feat", "pair_feat", "cyc", "sg", "small"):
        db.execute(f"DROP TABLE {table}")
    return names


def feature_label(name: str) -> str:
    """Plain-language label for a feature name."""
    fixed = {
        "log_usd": "Transfer size (log USD)",
        "same_cur": "Paid and received in the same currency",
        "self_bank": "Sender and receiver at the same bank",
        "pair_72h": "Earlier transfers from this sender to this receiver, 72 h",
        "recip_72h": "Transfers back from receiver to sender, 72 h",
        "cycle3_72h": "Three-account cycles this transfer closes, 72 h",
        "sg_peers_72h": "Other intermediaries passing the same source's money to this receiver, 72 h",
        "pay_format": "Payment format",
        "pay_cur": "Payment currency",
    }
    if name in fixed:
        return fixed[name]
    role, rest = name.split("_", 1)
    who = ROLES[role]
    per_account = {"since_in_h": "hours since it last received money (blank if not in 72 h)"}
    if rest in per_account:
        return f"{who}: {per_account[rest]}"
    stat, window = rest.rsplit("_", 1)
    return f"{who}: {ACCOUNT_STATS[stat]}, {window}"
