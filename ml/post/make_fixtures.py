"""Deterministic generator for the synthetic artifact set in artifacts/fixtures/."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from contract import MODELS, SCHEMAS, validate_artifacts  # noqa: E402

SEED = 0
N_ACCOUNTS = 400
N_BANKS = 8
N_TX = 3000
N_DAYS = 10
DAY_SPLIT = {"train": (0, 6), "val": (6, 8), "test": (8, 10)}
SPLIT_SIZE = {"train": 1800, "val": 600, "test": 600}
BASE_TS = 1_661_990_400
DAY = 86_400
TAIL_SECONDS = 6 * 3600
THRESHOLD = 0.5
PATTERN_TYPES = ("FAN-OUT", "FAN-IN", "CYCLE", "SCATTER-GATHER")
CURRENCIES = ("US Dollar", "Euro", "Swiss Franc", "Yen")
PAY_FORMATS = ("Cheque", "Credit Card", "ACH", "Wire", "Cash", "Reinvestment", "Bitcoin")
MISSED_PATTERNS = 2
DECOY_RINGS = 2


@dataclass
class Tx:
    ts: int
    src: int
    dst: int
    amount: float
    cur: str
    fmt: str
    laundering: int
    split: str
    pattern: int = -1
    ring: int = -1


@dataclass
class Plan:
    txs: list[Tx] = field(default_factory=list)
    pattern_type: list[str] = field(default_factory=list)
    pattern_split: list[str] = field(default_factory=list)


def _ring_edges(kind: str, nodes: np.ndarray) -> list[tuple[int, int]]:
    n = [int(x) for x in nodes]
    if kind == "FAN-OUT":
        return [(n[0], d) for d in n[1:4]]
    if kind == "FAN-IN":
        return [(s, n[0]) for s in n[1:4]]
    if kind == "CYCLE":
        return [(n[0], n[1]), (n[1], n[2]), (n[2], n[0])]
    return [(n[0], n[1]), (n[0], n[2]), (n[1], n[3]), (n[2], n[3])]


def _add_structure(rng, plan: Plan, kind: str, split: str, laundering: int, ring: int) -> list[Tx]:
    lo, hi = DAY_SPLIT[split]
    start = BASE_TS + int(rng.integers(lo, hi)) * DAY + int(rng.integers(0, 14 * 3600))
    if split == "test":
        start = min(start, BASE_TS + N_DAYS * DAY - TAIL_SECONDS - 4 * 3600)
    nodes = rng.choice(N_ACCOUNTS, size=4, replace=False)
    amount = float(rng.uniform(5_000, 60_000))
    cur = "Euro" if rng.random() < 0.15 else "US Dollar"
    fmt = str(rng.choice(PAY_FORMATS))
    pattern = -1
    if laundering:
        pattern = len(plan.pattern_type)
        plan.pattern_type.append(kind)
        plan.pattern_split.append(split)
    out = []
    for i, (src, dst) in enumerate(_ring_edges(kind, nodes)):
        tx = Tx(start + i * int(rng.integers(300, 3600)), src, dst, round(amount * 0.97**i, 2),
                cur, fmt, laundering, split, pattern, ring)
        out.append(tx)
    plan.txs += out
    return out


def _background(rng, plan: Plan, split: str, n: int) -> None:
    lo, hi = DAY_SPLIT[split]
    for _ in range(n):
        src, dst = rng.choice(N_ACCOUNTS, size=2, replace=False)
        cur = str(rng.choice(CURRENCIES, p=[0.7, 0.2, 0.05, 0.05]))
        plan.txs.append(Tx(
            ts=BASE_TS + lo * DAY + int(rng.integers(0, (hi - lo) * DAY)),
            src=int(src), dst=int(dst), amount=round(float(rng.lognormal(6.5, 1.4)), 2),
            cur=cur, fmt=str(rng.choice(PAY_FORMATS)), laundering=0, split=split,
        ))


def _plan(rng) -> tuple[Plan, int]:
    plan = Plan()
    test_kinds = [k for k in PATTERN_TYPES for _ in range(3)]
    for kind in test_kinds:
        _add_structure(rng, plan, kind, "test", 1, -1)
    _add_structure(rng, plan, "FAN-OUT", "train", 1, -1)
    _add_structure(rng, plan, "FAN-OUT", "val", 1, -1)

    test_patterns = [i for i, s in enumerate(plan.pattern_split) if s == "test"]
    missed = set(rng.choice(test_patterns, size=MISSED_PATTERNS, replace=False).tolist())
    detected = [p for p in test_patterns if p not in missed]
    ring_of_pattern = {p: r for r, p in enumerate(detected)}
    for tx in plan.txs:
        tx.ring = ring_of_pattern.get(tx.pattern, -1)

    n_rings = len(detected) + DECOY_RINGS
    for r in range(len(detected), n_rings):
        _add_structure(rng, plan, "FAN-OUT", "test", 0, r)
    for r in (0, 1):
        anchor = next(t for t in plan.txs if t.ring == r)
        plan.txs.append(Tx(anchor.ts + 60, anchor.src, int(rng.integers(0, N_ACCOUNTS)), 1_250.0,
                           anchor.cur, anchor.fmt, 0, "test", -1, r))

    for split in DAY_SPLIT:
        used = sum(t.split == split for t in plan.txs)
        _background(rng, plan, split, SPLIT_SIZE[split] - used)
    return plan, n_rings


def _prob(rng, labels: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    return np.where(labels == 1, rng.beta(a, b, len(labels)), rng.beta(c, d, len(labels)))


def build(out_dir: Path) -> None:
    rng = np.random.default_rng(SEED)
    plan, n_rings = _plan(rng)
    plan.txs.sort(key=lambda t: t.ts)
    n = len(plan.txs)

    banks = [f"{i % N_BANKS:03d}" for i in range(N_ACCOUNTS)]
    accts = [f"{0x800000000 + i * 4099:09X}" for i in range(N_ACCOUNTS)]
    last_ts = BASE_TS + N_DAYS * DAY - TAIL_SECONDS
    cols = {
        "edge_id": np.arange(n, dtype=np.int64),
        "ts": np.array([t.ts for t in plan.txs], dtype=np.int64),
        "from_acct": [accts[t.src] for t in plan.txs],
        "from_bank": [banks[t.src] for t in plan.txs],
        "to_acct": [accts[t.dst] for t in plan.txs],
        "to_bank": [banks[t.dst] for t in plan.txs],
        "amount_paid": np.array([t.amount for t in plan.txs]),
        "pay_cur": [t.cur for t in plan.txs],
        "amount_recv": np.array([t.amount for t in plan.txs]),
        "recv_cur": [t.cur for t in plan.txs],
        "pay_format": [t.fmt for t in plan.txs],
        "is_laundering": np.array([t.laundering for t in plan.txs], dtype=np.int8),
        "split": [t.split for t in plan.txs],
        "in_tail": np.array([t.split == "test" and t.ts >= last_ts for t in plan.txs]),
    }
    tx_table = pa.table(cols, schema=SCHEMAS["transactions"])

    test_idx = np.array([i for i, t in enumerate(plan.txs) if t.split == "test"])
    labels = cols["is_laundering"][test_idx]
    in_ring = np.array([plan.txs[i].ring >= 0 for i in test_idx])
    missed = np.array([plan.txs[i].pattern >= 0 and plan.txs[i].ring < 0 for i in test_idx])
    benign_ring = in_ring & (labels == 0)

    probs = {}
    for model, params in (("multi_pna_eu", (4, 2.2, 1, 11)), ("mega_pna", (5, 1.8, 1, 13))):
        p = _prob(rng, labels, *params)
        p = np.where(benign_ring, rng.uniform(0.55, 0.9, len(p)), p)
        p = np.where(missed, rng.uniform(0.05, 0.3, len(p)), p)
        probs[model] = p.astype(np.float32)
    probs["mega_pna_ens"] = ((probs["multi_pna_eu"] + probs["mega_pna"]) / 2).astype(np.float32)

    scores = {
        "edge_id": np.concatenate([test_idx.astype(np.int64)] * len(MODELS)),
        "model": [m for m in MODELS for _ in test_idx],
        "prob": np.concatenate([probs[m] for m in MODELS]),
    }
    scores["flagged"] = scores["prob"] >= THRESHOLD
    scores_table = pa.table(scores, schema=SCHEMAS["scores"])

    ens = dict(zip(test_idx.tolist(), probs["mega_pna_ens"].tolist()))
    ring_edge_ids = {r: [i for i in test_idx if plan.txs[i].ring == r] for r in range(n_rings)}
    pattern_edge_ids: dict[int, list[int]] = {}
    for i, t in enumerate(plan.txs):
        if t.pattern >= 0:
            pattern_edge_ids.setdefault(t.pattern, []).append(i)

    ring_rows = []
    for r, edges in ring_edge_ids.items():
        pats = {plan.txs[i].pattern for i in edges if plan.txs[i].pattern >= 0}
        pid = pats.pop() if pats else None
        members = {plan.txs[i].src for i in edges} | {plan.txs[i].dst for i in edges}
        overlap = 0.0
        if pid is not None:
            truth = set(pattern_edge_ids[pid])
            overlap = len(truth & set(edges)) / len(truth | set(edges))
        usd = all(plan.txs[i].cur == "US Dollar" for i in edges)
        ring_rows.append({
            "ring_id": r,
            "n_accounts": len(members),
            "n_edges": len(edges),
            "total_amount_usd": round(sum(plan.txs[i].amount for i in edges), 2) if usd else None,
            "max_risk": max(ens[i] for i in edges),
            "first_ts": min(plan.txs[i].ts for i in edges),
            "last_ts": max(plan.txs[i].ts for i in edges),
            "matched_pattern_id": pid,
            "matched_type": plan.pattern_type[pid] if pid is not None else None,
            "overlap": overlap,
        })
    rings_table = pa.Table.from_pylist(ring_rows, schema=SCHEMAS["rings"])
    ring_edges_table = pa.table({
        "ring_id": [r for r, es in ring_edge_ids.items() for _ in es],
        "edge_id": [i for es in ring_edge_ids.values() for i in es],
    }, schema=SCHEMAS["ring_edges"])
    patterns_table = pa.table({
        "pattern_id": [p for p, es in sorted(pattern_edge_ids.items()) for _ in es],
        "type": [plan.pattern_type[p] for p, es in sorted(pattern_edge_ids.items()) for _ in es],
        "edge_id": [i for _, es in sorted(pattern_edge_ids.items()) for i in es],
    }, schema=SCHEMAS["patterns"])

    risk: dict[int, list[float]] = {a: [] for a in range(N_ACCOUNTS)}
    flagged = dict.fromkeys(range(N_ACCOUNTS), 0)
    n_in = dict.fromkeys(range(N_ACCOUNTS), 0)
    n_out = dict.fromkeys(range(N_ACCOUNTS), 0)
    touch, sender, in_pattern = (set() for _ in range(3))
    ring_of_acct: dict[int, int] = {}
    for i, t in enumerate(plan.txs):
        n_out[t.src] += 1
        n_in[t.dst] += 1
        if t.laundering:
            touch |= {t.src, t.dst}
            sender.add(t.src)
        if t.pattern >= 0:
            in_pattern |= {t.src, t.dst}
        if t.ring >= 0:
            ring_of_acct.setdefault(t.src, t.ring)
            ring_of_acct.setdefault(t.dst, t.ring)
        if i in ens:
            for a in (t.src, t.dst):
                risk[a].append(ens[i])
                flagged[a] += ens[i] >= THRESHOLD
    acct_rows = [{
        "acct_key": f"{banks[a]}:{accts[a]}",
        "risk_max": max(risk[a], default=0.0),
        "risk_mean": float(np.mean(risk[a])) if risk[a] else 0.0,
        "n_in": n_in[a],
        "n_out": n_out[a],
        "n_flagged": int(flagged[a]),
        "label_touch": int(a in touch),
        "label_sender": int(a in sender),
        "in_pattern": int(a in in_pattern),
        "ring_id": ring_of_acct.get(a),
    } for a in range(N_ACCOUNTS)]
    accounts_table = pa.Table.from_pylist(acct_rows, schema=SCHEMAS["accounts"])

    tables = {
        "transactions": tx_table, "scores": scores_table, "accounts": accounts_table,
        "rings": rings_table, "ring_edges": ring_edges_table, "patterns": patterns_table,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        pq.write_table(table, out_dir / f"{name}.parquet", compression="zstd")
    (out_dir / "metrics.json").write_text(json.dumps(_metrics(), indent=2) + "\n", encoding="utf-8")


def _metrics() -> dict:
    def block(f1, f1_std, pr_auc, precision, recall, threshold, f1_no_tail, a, b):
        return {
            "seeds": [0, 1, 2], "f1_mean": f1, "f1_std": f1_std, "pr_auc_mean": pr_auc,
            "precision_mean": precision, "recall_mean": recall, "threshold": threshold,
            "threshold_source": "val", "f1_no_tail": f1_no_tail, "ring_recall_A": a, "ring_recall_B": b,
        }

    return {
        "models": {
            "multi_pna_eu": block(66.4, 2.9, 0.62, 0.71, 0.63, 0.46, 67.2, None, None),
            "mega_pna": block(72.8, 1.7, 0.69, 0.78, 0.69, 0.51, 73.5, None, None),
            "mega_pna_ens": block(74.3, 0.9, 0.71, 0.80, 0.70, 0.5, 75.0, 0.83, 0.67),
        },
        "published": {
            "multi_pna_eu": {"f1_mean": 68.16, "f1_std": 2.65},
            "mega_pna": {"f1_mean": 74.01, "f1_std": 1.55},
        },
    }


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "artifacts" / "fixtures"
    build(target)
    problems = validate_artifacts(target)
    if problems:
        sys.exit("\n".join(problems))
    print(f"wrote fixtures to {target}")
