"""Deterministic generator for the early-warning artifacts in artifacts/fixtures/.

Reads the transactions, scores, patterns, rings and accounts written by make_fixtures.py and
adds the files of docs/early-warning.md section 4 beside them. Existing files are not changed.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ml.early.contract import (  # noqa: E402
    CADENCES, CRITERIA, EARLY_SCHEMA_VERSION, EARLY_SCHEMAS, EARLY_SCORERS, validate_early,
)
from ml.early.rings import MIN_ACCOUNTS  # noqa: E402

SEED = 0
THRESHOLD = 0.5
THRESHOLD_LOW = 0.3
CONTEXT_SECONDS = 72 * 3600
HOUR = 3600
DAY = 86_400
WATCHLIST_SIZE = 5
BOOTSTRAPS = 1000
FEATURES = (
    ("u_vel_6h", "Sender's transfers, 6 h", 0.14),
    ("u_vel_24h", "Sender's transfers, 24 h", 0.11),
    ("u_vel_72h", "Sender's transfers, 72 h", 0.07),
    ("u_fanout_24h", "Sender's distinct recipients, 24 h", 0.16),
    ("v_fanin_24h", "Recipient's distinct senders, 24 h", 0.13),
    ("u_passthrough", "Share of received money the sender passed on", 0.09),
    ("u_delay_recv", "Hours since the sender last received money", 0.08),
    ("u_age_days", "Sender's account age, days", 0.04),
    ("pair_history", "Earlier transfers between this pair", 0.05),
    ("reciprocal_72h", "Reciprocal transfers, 72 h", 0.04),
    ("cycle_close", "Closes a three-account cycle", 0.05),
    ("shared_hops", "Shared intermediaries, scatter-gather", 0.04),
)


def _key(bank: str, acct: str) -> str:
    return f"{bank}:{acct}"


def _usd_rates(transactions: list[dict]) -> dict[str, float]:
    ratios = defaultdict(list)
    for row in transactions:
        if row["recv_cur"] == "US Dollar" and row["pay_cur"] != "US Dollar" and row["amount_paid"] > 0:
            ratios[row["pay_cur"]].append(row["amount_recv"] / row["amount_paid"])
    return {"US Dollar": 1.0, **{cur: statistics.median(values) for cur, values in ratios.items()}}


def _context_case(patterns: dict[int, dict], matched: set[int], test: list[dict],
                  in_ring: set[int]) -> tuple[set[int], set[int]]:
    """A detected pattern the base model misses, and the earlier benign alert that lets the context rule catch it."""
    benign = [r for r in test if not r["is_laundering"] and r["edge_id"] not in in_ring]
    for pid in sorted(matched):
        first = patterns[pid]["rows"][0]
        prior = [r["edge_id"] for r in benign if first["ts"] - CONTEXT_SECONDS <= r["ts"] < first["ts"]
                 and {r["src"], r["dst"]} & {first["src"], first["dst"]}]
        if prior:
            return set(patterns[pid]["edges"]), {prior[0]}
    return set(), set()


def _probabilities(rng, test: list[dict], missed: set[int], in_ring: set[int], position: dict[int, int],
                   weak: set[int], boosted: set[int]) -> np.ndarray:
    prob = np.empty(len(test))
    for i, row in enumerate(test):
        if row["edge_id"] in weak:
            prob[i] = rng.uniform(THRESHOLD_LOW, THRESHOLD - 0.02)
        elif row["edge_id"] in boosted:
            prob[i] = rng.uniform(THRESHOLD, 0.7)
        elif row["is_laundering"] and row["edge_id"] in missed:
            prob[i] = rng.uniform(0.05, 0.45)
        elif row["is_laundering"]:
            prob[i] = rng.beta(1.6 + 1.6 * position[row["edge_id"]], 2.2)
        elif row["edge_id"] in in_ring:
            prob[i] = rng.uniform(0.4, 0.9)
        else:
            prob[i] = rng.beta(1, 13)
    return prob.astype(np.float32)


def _context_flags(test: list[dict], prob: np.ndarray) -> np.ndarray:
    last_alert: dict[str, int] = {}
    ctx = np.zeros(len(test), dtype=bool)
    for i, row in enumerate(test):
        ends = (_key(row["from_bank"], row["from_acct"]), _key(row["to_bank"], row["to_acct"]))
        if prob[i] >= THRESHOLD:
            ctx[i] = True
            for end in ends:
                last_alert[end] = row["ts"]
        elif prob[i] >= THRESHOLD_LOW:
            ctx[i] = any(end in last_alert and row["ts"] - last_alert[end] <= CONTEXT_SECONDS
                         for end in ends)
    return ctx


def _reasons(rng, edge_ids: list[int]) -> list[dict]:
    names = [name for name, _, _ in FEATURES]
    weights = np.array([share for _, _, share in FEATURES])
    rows = []
    for edge_id in edge_ids:
        picked = rng.choice(len(names), size=3, replace=False, p=weights / weights.sum())
        contributions = np.sort(rng.uniform(0.2, 2.5, 3))[::-1]
        for rank, (index, contribution) in enumerate(zip(picked, contributions), start=1):
            rows.append({"edge_id": edge_id, "rank": rank, "feature": names[index],
                         "value": round(float(rng.lognormal(1.5, 1.0)), 3),
                         "contribution": float(contribution)})
    return rows


def _components(edges: list[dict]) -> list[list[dict]]:
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for row in edges:
        parent[find(row["src"])] = find(row["dst"])
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in edges:
        groups[find(row["src"])].append(row)
    rings = [g for g in groups.values() if len({end for r in g for end in (r["src"], r["dst"])}) >= MIN_ACCOUNTS]
    return sorted(rings, key=lambda g: (min(r["ts"] for r in g), min(r["edge_id"] for r in g)))


def _rings(components: list[list[dict]], prob: dict[int, float], usd: dict[int, float],
           patterns: dict[int, dict]) -> tuple[list[dict], list[dict]]:
    ring_rows, edge_rows = [], []
    for ring_id, edges in enumerate(components):
        ids = {r["edge_id"] for r in edges}
        best = max(((len(ids & p["edges"]) / len(ids | p["edges"]), -pid) for pid, p in patterns.items()
                    if ids & p["edges"]), default=None)
        pid = -best[1] if best else None
        ring_rows.append({
            "ring_id": ring_id,
            "n_accounts": len({r["src"] for r in edges} | {r["dst"] for r in edges}),
            "n_edges": len(edges),
            "first_alert_ts": min(r["ts"] for r in edges),
            "last_ts": max(r["ts"] for r in edges),
            "usd_total": round(sum(usd[r["edge_id"]] for r in edges), 2),
            "max_prob": max(prob[r["edge_id"]] for r in edges),
            "matched_pattern_id": pid,
            "matched_type": patterns[pid]["type"] if pid is not None else None,
            "overlap": best[0] if best else None,
        })
        edge_rows += [{"ring_id": ring_id, "edge_id": r["edge_id"]} for r in sorted(edges, key=lambda r: r["edge_id"])]
    return ring_rows, edge_rows


def _watchlist(components: list[list[dict]], test: list[dict], in_pattern: dict[str, int]) -> list[dict]:
    alerted = {end for edges in components for r in edges for end in (r["src"], r["dst"])}
    rows = []
    for ring_id, edges in enumerate(components):
        members = {end for r in edges for end in (r["src"], r["dst"])}
        links: dict[str, int] = defaultdict(int)
        for r in test:
            for inside, outside in ((r["src"], r["dst"]), (r["dst"], r["src"])):
                if inside in members and outside not in alerted:
                    links[outside] += 1
        total = sum(links.values())
        top = sorted(links.items(), key=lambda kv: (-kv[1], kv[0]))[:WATCHLIST_SIZE]
        rows += [{"ring_id": ring_id, "rank": rank, "acct_key": key, "score": count / total,
                  "links": count, "in_pattern": in_pattern[key]}
                 for rank, (key, count) in enumerate(top, start=1)]
    return rows


def _delivery(cadence: str, alert_ts: int, window_end: int) -> int:
    if cadence == "realtime":
        return alert_ts
    if cadence == "hourly":
        return (alert_ts // HOUR + 1) * HOUR
    if cadence == "daily":
        return (alert_ts // DAY + 1) * DAY
    return window_end


def _earliness(patterns: dict[int, dict], alerts: dict[str, list[dict]], usd: dict[int, float],
               test: list[dict], limits: dict[str, int]) -> list[dict]:
    rows = []
    for subset, limit in limits.items():
        window_end = max(r["ts"] for r in test if r["ts"] < limit)
        for pid, pattern in sorted(patterns.items(), key=lambda kv: (kv[1]["start"], kv[0])):
            if not test[0]["ts"] <= pattern["start"] < limit:
                continue
            transfers = [r for r in pattern["rows"] if r["ts"] < limit]
            accounts = {end for r in transfers for end in (r["src"], r["dst"])}
            members = {end for r in pattern["rows"] for end in (r["src"], r["dst"])}
            for scorer in EARLY_SCORERS:
                scored = [r for r in alerts[scorer] if r["ts"] < limit]
                first = {
                    "edge": min((r["ts"] for r in scored if r["edge_id"] in pattern["edges"]), default=None),
                    "account": min((r["ts"] for r in scored if r["ts"] >= pattern["start"]
                                    and {r["src"], r["dst"]} & members), default=None),
                }
                for cadence in CADENCES:
                    for criterion in CRITERIA:
                        base = {
                            "scorer": scorer, "cadence": cadence, "criterion": criterion, "subset": subset,
                            "pattern_id": pid, "type": pattern["type"], "start_ts": pattern["start"],
                            "end_ts": max(r["ts"] for r in transfers), "n_transfers": len(transfers),
                            "n_accounts": len(accounts), "usd_total": sum(usd[r["edge_id"]] for r in transfers),
                        }
                        if first[criterion] is None:
                            rows.append({**base, "caught": False, "detect_ts": None, "lead_hours": None,
                                         "transfers_at_alert": None, "accounts_at_alert": None,
                                         "usd_at_alert": None})
                            continue
                        detect = _delivery(cadence, first[criterion], window_end)
                        seen = [r for r in transfers if r["ts"] <= detect]
                        rows.append({
                            **base, "caught": True, "detect_ts": detect,
                            "lead_hours": (detect - pattern["start"]) / HOUR,
                            "transfers_at_alert": len(seen),
                            "accounts_at_alert": len({end for r in seen for end in (r["src"], r["dst"])}),
                            "usd_at_alert": sum(usd[r["edge_id"]] for r in seen),
                        })
    return rows


def _interval(values: np.ndarray) -> list[float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return [round(float(low), 4), round(float(high), 4)]


def _summary_row(scorer: str, cadence: str, criterion: str, subset: str, rows: list[dict],
                 alerts_per_day: float, at_start: set[int]) -> dict:
    n = len(rows)
    caught = [r for r in rows if r["caught"]]
    later = [r["lead_hours"] for r in caught if r["pattern_id"] not in at_start]
    resample = np.random.default_rng(0).integers(0, n, size=(BOOTSTRAPS, n))
    flags = np.array([r["caught"] for r in rows])
    leads = np.array([r["lead_hours"] if r["caught"] else np.nan for r in rows])
    medians = [np.median(sample[~np.isnan(sample)]) for sample in leads[resample]
               if not np.isnan(sample).all()]
    usd_total = sum(r["usd_total"] for r in caught)
    median = statistics.median
    return {
        "scorer": scorer, "causal": scorer != "mega_pna_ens", "cadence": cadence,
        "criterion": criterion, "subset": subset, "n_patterns": n, "caught": len(caught),
        "catch_rate": round(len(caught) / n, 4), "catch_rate_ci": _interval(flags[resample].mean(axis=1)),
        "median_lead_hours": round(median(r["lead_hours"] for r in caught), 4) if caught else None,
        "median_lead_ci": _interval(np.array(medians)) if medians else None,
        "caught_at_start": sum(r["pattern_id"] in at_start for r in caught),
        "median_lead_hours_later": round(median(later), 4) if later else None,
        "median_transfer_share": round(median(r["transfers_at_alert"] / r["n_transfers"] for r in caught), 4)
        if caught else None,
        "median_accounts_at_alert": float(median(r["accounts_at_alert"] for r in caught)) if caught else None,
        "usd_before_share": round(sum(r["usd_at_alert"] for r in caught) / usd_total, 4) if usd_total else None,
        "caught_within_24h": round(sum(r["caught"] and r["lead_hours"] <= 24 for r in rows) / n, 4),
        "alerts_per_day": round(alerts_per_day, 4),
    }


def _f1(truth: np.ndarray, flagged: np.ndarray) -> tuple[float, float, float]:
    tp = int((truth & flagged).sum())
    precision = tp / flagged.sum() if flagged.any() else 0.0
    recall = tp / truth.sum()
    return (2 * precision * recall / (precision + recall) if tp else 0.0), precision, recall


def _average_precision(truth: np.ndarray, prob: np.ndarray) -> float:
    order = np.argsort(-prob, kind="stable")
    hits = truth[order]
    precision_at = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float((precision_at * hits).sum() / hits.sum())


def build(directory: Path) -> None:
    rng = np.random.default_rng(SEED)
    transactions = pq.read_table(directory / "transactions.parquet").to_pylist()
    rates = _usd_rates(transactions)
    usd = {r["edge_id"]: r["amount_paid"] * rates.get(r["pay_cur"], 0.0) for r in transactions}
    for r in transactions:
        r["src"], r["dst"] = _key(r["from_bank"], r["from_acct"]), _key(r["to_bank"], r["to_acct"])
    by_id = {r["edge_id"]: r for r in transactions}
    test = sorted((r for r in transactions if r["split"] == "test"), key=lambda r: (r["ts"], r["edge_id"]))
    train_rows = sum(r["split"] == "train" for r in transactions)
    cutoff = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))["tail_cutoff_ts"]
    window = (test[0]["ts"], test[-1]["ts"])
    limits = {"all": window[1] + 1, "no_tail": cutoff}

    patterns: dict[int, dict] = {}
    for row in pq.read_table(directory / "patterns.parquet").to_pylist():
        pattern = patterns.setdefault(row["pattern_id"], {"type": row["type"], "edges": set()})
        pattern["edges"].add(row["edge_id"])
    for pattern in patterns.values():
        pattern["rows"] = sorted((by_id[i] for i in pattern["edges"]), key=lambda r: (r["ts"], r["edge_id"]))
        pattern["start"] = pattern["rows"][0]["ts"]
    rings = pq.read_table(directory / "rings.parquet").to_pylist()
    matched = {r["matched_pattern_id"] for r in rings if r["matched_pattern_id"] is not None}
    missed = {i for pid, p in patterns.items() if p["rows"][0]["split"] == "test" and pid not in matched
              for i in p["edges"]}
    in_ring = {r["edge_id"] for r in pq.read_table(directory / "ring_edges.parquet").to_pylist()}

    position = {r["edge_id"]: i for p in patterns.values() for i, r in enumerate(p["rows"])}
    weak, boosted = _context_case(patterns, matched, test, in_ring)
    prob = _probabilities(rng, test, missed, in_ring, position, weak, boosted)
    flagged = prob >= THRESHOLD
    flagged_ctx = _context_flags(test, prob)
    scores = pa.table({
        "edge_id": [r["edge_id"] for r in test], "prob": prob, "flagged": flagged,
        "flagged_ctx": flagged_ctx,
    }, schema=EARLY_SCHEMAS["early_scores"])

    alert_edges = [test[i] for i in np.flatnonzero(flagged_ctx)]
    reasons = pa.Table.from_pylist(_reasons(rng, [r["edge_id"] for r in alert_edges]),
                                   schema=EARLY_SCHEMAS["early_reasons"])
    components = _components(alert_edges)
    prob_by_edge = {r["edge_id"]: float(p) for r, p in zip(test, prob)}
    ring_rows, ring_edge_rows = _rings(components, prob_by_edge, usd, patterns)

    in_pattern = {row["acct_key"]: row["in_pattern"]
                  for row in pq.read_table(directory / "accounts.parquet").to_pylist()}
    watch_rows = _watchlist(components, test, in_pattern)
    alerted = {end for edges in components for r in edges for end in (r["src"], r["dst"])}
    candidates = {end for r in test for end in (r["src"], r["dst"])} - alerted

    ens = {row["edge_id"] for row in pq.read_table(
        directory / "scores.parquet", filters=[("model", "=", "mega_pna_ens"), ("flagged", "=", True)],
    ).to_pylist()}
    alerts = {
        "early_gbt": [r for r, f in zip(test, flagged) if f],
        "early_ctx": alert_edges,
        "mega_pna_ens": [r for r in test if r["edge_id"] in ens],
    }
    earliness_rows = _earliness(patterns, alerts, usd, test, limits)

    summary = []
    for scorer in EARLY_SCORERS:
        for cadence in CADENCES:
            for criterion in CRITERIA:
                for subset in limits:
                    rows = [r for r in earliness_rows if (r["scorer"], r["cadence"], r["criterion"],
                                                          r["subset"]) == (scorer, cadence, criterion, subset)]
                    at_start = {r["pattern_id"] for r in earliness_rows
                                if (r["scorer"], r["cadence"], r["criterion"], r["subset"])
                                == (scorer, "realtime", criterion, subset) and r["caught"] and r["lead_hours"] == 0}
                    n_alerts = sum(r["ts"] < limits[subset] for r in alerts[scorer])
                    days = (limits[subset] - window[0]) / DAY
                    summary.append(_summary_row(scorer, cadence, criterion, subset, rows, n_alerts / days, at_start))

    truth = np.array([bool(r["is_laundering"]) for r in test])
    before_tail = np.array([r["ts"] < cutoff for r in test])
    f1, precision, recall = _f1(truth, flagged)
    early = {
        "schema_version": EARLY_SCHEMA_VERSION,
        "model": {
            "name": "early_gbt", "threshold": THRESHOLD, "threshold_low": THRESHOLD_LOW, "val_f1": 0.71,
            "test_f1": round(f1, 4), "test_f1_no_tail": round(_f1(truth & before_tail, flagged & before_tail)[0], 4),
            "test_f1_ctx": round(_f1(truth, flagged_ctx)[0], 4), "precision": round(precision, 4),
            "recall": round(recall, 4), "pr_auc": round(_average_precision(truth, prob), 4),
            "n_features": len(FEATURES), "train_rows": train_rows, "best_iteration": 137,
        },
        "features": [{"feature": name, "label": label, "gain_share": share} for name, label, share in FEATURES],
        "summary": summary,
        "rings": {
            "n_rings": len(ring_rows),
            "matched": sum(r["matched_pattern_id"] is not None for r in ring_rows),
            "watchlist_precision": round(statistics.fmean(r["in_pattern"] for r in watch_rows), 4),
            "watchlist_base_rate": round(statistics.fmean(in_pattern[key] for key in candidates), 4),
        },
        "window": {"start_ts": window[0], "end_ts": window[1]},
        "tail_cutoff_ts": cutoff,
    }

    tables = {
        "early_scores": scores,
        "early_reasons": reasons,
        "early_rings": pa.Table.from_pylist(ring_rows, schema=EARLY_SCHEMAS["early_rings"]),
        "early_ring_edges": pa.Table.from_pylist(ring_edge_rows, schema=EARLY_SCHEMAS["early_ring_edges"]),
        "early_watchlist": pa.Table.from_pylist(watch_rows, schema=EARLY_SCHEMAS["early_watchlist"]),
        "earliness": pa.Table.from_pylist(earliness_rows, schema=EARLY_SCHEMAS["earliness"]),
    }
    for name, table in tables.items():
        pq.write_table(table, directory / f"{name}.parquet", compression="zstd")
    (directory / "early.json").write_text(json.dumps(early, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "artifacts" / "fixtures"
    build(target)
    problems = validate_early(target)
    if problems:
        sys.exit("\n".join(problems))
    print(f"wrote early-warning fixtures to {target}")
