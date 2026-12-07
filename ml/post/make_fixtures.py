"""Deterministic generator for the synthetic artifact set in artifacts/fixtures/."""

from __future__ import annotations

import json
import math
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from contract import ALERT_FRACTION, B_FRACTION, MODELS, SCHEMAS, validate_artifacts  # noqa: E402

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
TAIL_CUTOFF_TS = BASE_TS + N_DAYS * DAY - TAIL_SECONDS
CODE_VERSION = "fixture"
THRESHOLD = 0.5
FIXTURE_MODELS = tuple(m for m in MODELS if m != "gbt_baseline")
DEFAULT_MODEL = "mega_pna_ens"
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


def _top_k(values: np.ndarray, k: int) -> np.ndarray:
    mask = np.zeros(len(values), dtype=bool)
    mask[np.argsort(-values, kind="stable")[:k]] = True
    return mask


def build(out_dir: Path) -> None:
    rng = np.random.default_rng(SEED)
    plan, n_rings = _plan(rng)
    plan.txs.sort(key=lambda t: t.ts)
    n = len(plan.txs)

    banks = [f"{i % N_BANKS:03d}" for i in range(N_ACCOUNTS)]
    accts = [f"{0x800000000 + i * 4099:09X}" for i in range(N_ACCOUNTS)]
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
        "in_tail": np.array([t.split == "test" and t.ts >= TAIL_CUTOFF_TS for t in plan.txs]),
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

    n_b01 = math.ceil(B_FRACTION * len(test_idx))
    scores = {
        "edge_id": np.concatenate([test_idx.astype(np.int64)] * len(FIXTURE_MODELS)),
        "model": [m for m in FIXTURE_MODELS for _ in test_idx],
        "prob": np.concatenate([probs[m] for m in FIXTURE_MODELS]),
    }
    scores["flagged"] = scores["prob"] >= THRESHOLD
    scores["flagged_b01"] = np.concatenate([_top_k(probs[m], n_b01) for m in FIXTURE_MODELS])
    scores_table = pa.table(scores, schema=SCHEMAS["scores"])

    ens = dict(zip(test_idx.tolist(), probs[DEFAULT_MODEL].tolist()))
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
    account_risk = {a: max(r) for a, r in risk.items() if r}
    alerted = _top_accounts(account_risk)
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
        "alerted_1pct": a in alerted,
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
    (out_dir / "metrics.json").write_text(json.dumps(_metrics(_ring_metrics(plan, ens, pattern_edge_ids)), indent=2) + "\n", encoding="utf-8")


def _top_accounts(account_risk: dict[int, float]) -> set[int]:
    k = math.ceil(ALERT_FRACTION * len(account_risk))
    return set(sorted(account_risk, key=lambda a: (-account_risk[a], a))[:k])


def _ring_recall(plan: Plan, ens: dict[int, float], edge_ids: list[int], patterns: dict[int, list[int]],
                 tail_included: bool) -> dict:
    window = set(edge_ids)
    account_risk: dict[int, float] = {}
    for i in edge_ids:
        for a in (plan.txs[i].src, plan.txs[i].dst):
            account_risk[a] = max(account_risk.get(a, 0.0), ens[i])
    alerted = _top_accounts(account_risk)
    n_flagged = math.ceil(B_FRACTION * len(edge_ids))
    flagged = set(sorted(edge_ids, key=lambda i: (-ens[i], i))[:n_flagged])

    caught_a = caught_b = evaluable = 0
    for edges in patterns.values():
        in_window = [i for i in edges if i in window]
        if not in_window:
            continue
        evaluable += 1
        members = {a for i in in_window for a in (plan.txs[i].src, plan.txs[i].dst)}
        caught_a += len(members & alerted) / len(members) >= 0.5
        caught_b += bool(flagged & set(in_window))

    def recall(caught: int, budget: int, criterion: str) -> dict:
        return {"value": caught / evaluable, "n_caught": caught, "n_evaluable": evaluable,
                "budget": budget, "criterion": criterion, "tail_included": tail_included}

    precision = sum(any(plan.txs[i].laundering and a in (plan.txs[i].src, plan.txs[i].dst)
                        for i in edge_ids) for a in alerted) / len(alerted)
    return {
        "A": recall(caught_a, len(alerted),
                    "alert top 1% of accounts; caught if >=50% of a pattern's test-window accounts are alerted"),
        "B": recall(caught_b, len(flagged),
                    "flag top 0.1% of test edges; caught if >=1 test-window pattern edge is flagged"),
        "precision": precision,
    }


def _ring_metrics(plan: Plan, ens: dict[int, float], patterns: dict[int, list[int]]) -> dict:
    all_test = sorted(ens)
    no_tail = [i for i in all_test if plan.txs[i].ts < TAIL_CUTOFF_TS]
    full = _ring_recall(plan, ens, all_test, patterns, True)
    trimmed = _ring_recall(plan, ens, no_tail, patterns, False)
    return {
        "A": full["A"], "A_no_tail": trimmed["A"], "B": full["B"], "B_no_tail": trimmed["B"],
        "account_precision_at_1pct": full["precision"],
        "n_patterns_total": len(patterns),
    }


_RUNS = {
    "multi_pna_eu": [
        (0, 400, 400, "complete", 66.9, 66.1, 66.9, 0.62),
        (1, 400, 400, "complete", 64.8, 65.2, 65.9, 0.60),
        (2, 212, 400, "partial", 58.0, 57.6, 58.4, 0.51),
    ],
    "mega_pna": [
        (0, 400, 400, "complete", 73.9, 72.4, 73.1, 0.70),
        (1, 400, 400, "complete", 72.1, 71.6, 72.6, 0.68),
        (2, 400, 400, "complete", 73.0, 74.0, 74.5, 0.71),
    ],
}


_PRECISION_RECALL_NO_TAIL = {
    "multi_pna_eu": (0.71, 0.63, 0.7),
    "mega_pna": (0.78, 0.69, 0.6),
}


def _mean_std(values: list[float]) -> tuple[float, float | None]:
    return round(statistics.fmean(values), 2), (round(statistics.stdev(values), 2) if len(values) > 1 else None)


def _model_block(model: str) -> dict:
    keys = ("seed", "epochs_run", "target_epochs", "status", "val_f1", "f1_argmax", "f1_tuned", "pr_auc")
    runs = [{**dict(zip(keys[:4], r[:4])), "code_version": CODE_VERSION, **dict(zip(keys[4:], r[4:]))}
            for r in _RUNS[model]]
    done = [r for r in runs if r["status"] == "complete"]
    precision, recall, no_tail_gain = _PRECISION_RECALL_NO_TAIL[model]
    argmax, tuned = _mean_std([r["f1_argmax"] for r in done]), _mean_std([r["f1_tuned"] for r in done])
    return {
        "runs": runs,
        "n_seeds": len(done),
        "preliminary": len(done) < 3,
        "score_seed": sorted(done, key=lambda r: r["val_f1"])[len(done) // 2]["seed"],
        "f1_argmax_mean": argmax[0], "f1_argmax_std": argmax[1],
        "f1_tuned_mean": tuned[0], "f1_tuned_std": tuned[1],
        "threshold": 0.5, "threshold_source": "val",
        "f1_no_tail_argmax_mean": round(argmax[0] + no_tail_gain, 2), "f1_no_tail_argmax_std": argmax[1],
        "precision_mean": precision, "recall_mean": recall,
        "pr_auc_mean": round(statistics.fmean(r["pr_auc"] for r in done), 2),
    }


def _metrics(rings: dict) -> dict:
    ens = {
        "runs": [], "n_seeds": 3, "preliminary": False, "score_seed": None,
        "f1_argmax_mean": 74.3, "f1_argmax_std": None, "f1_tuned_mean": 74.9, "f1_tuned_std": None,
        "threshold": 0.5, "threshold_source": "val",
        "f1_no_tail_argmax_mean": 75.0, "f1_no_tail_argmax_std": None,
        "precision_mean": 0.8, "recall_mean": 0.7, "pr_auc_mean": 0.72,
    }
    return {
        "schema_version": 2,
        "default_model": DEFAULT_MODEL,
        "tail_cutoff_ts": TAIL_CUTOFF_TS,
        "models": {
            "multi_pna_eu": _model_block("multi_pna_eu"),
            "mega_pna": _model_block("mega_pna"),
            "mega_pna_ens": ens,
        },
        "rings": rings,
        "published": {
            "multi_pna_eu": {"f1_mean": 68.16, "f1_std": 2.65,
                             "source": "Multi-GNN AAAI 2024 (arXiv 2306.11586) Table 2"},
            "mega_pna": {"f1_mean": 74.01, "f1_std": 1.55,
                         "source": "MEGA TMLR (arXiv 2412.00241) Table 16"},
        },
    }


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "artifacts" / "fixtures"
    build(target)
    problems = validate_artifacts(target)
    if problems:
        sys.exit("\n".join(problems))
    print(f"wrote fixtures to {target}")
