"""Build the early-warning artifacts.

python -m ml.early.build <artifacts dir> [--work <dir>] [--out <dir>] [--same-minute] [--drop <feature,...>]

Inputs are read from the artifacts dir. --out writes the results elsewhere, for ablations: --same-minute lets a
transfer see other transfers of its own minute, and --drop leaves features out of the model.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .contract import EARLY_SCHEMAS, validate_early
from .features import MOTIF_WINDOW, build_features, feature_label, load_transfers
from .model import best_f1_threshold, context_flags, f1_at, load_frame, pr_auc, top_reasons, train, tune_low
from .replay import CADENCES, CRITERIA, caught_at_start, replay, summarise
from .rings import build_rings, match_patterns, watchlist

log = logging.getLogger("ml.early")
GNN = "mega_pna_ens"


def _write(directory: Path, name: str, frame: pd.DataFrame) -> None:
    schema = EARLY_SCHEMAS[name]
    table = pa.Table.from_pandas(frame[schema.names], schema=schema, preserve_index=False)
    pq.write_table(table, directory / f"{name}.parquet")


def _edges(db: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return db.execute("SELECT edge_id, ts, u, v, usd, split, in_tail FROM tx ORDER BY edge_id").df()


def build(artifacts: Path, work: Path, out: Path | None = None, same_minute: bool = False,
          drop: tuple[str, ...] = ()) -> dict:
    out = out or artifacts
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    started = time.time()
    db_path = work / "early.duckdb"
    db_path.unlink(missing_ok=True)
    db = duckdb.connect(str(db_path))
    db.execute("SET memory_limit = '4GB'; SET preserve_insertion_order = false")
    load_transfers(db, str(artifacts / "transactions.parquet"))
    names = [name for name in build_features(db, same_minute) if name not in drop]
    log.info("features: %d in %.0f s", len(names), time.time() - started)

    frame = load_frame(db, names)
    booster = train(frame, names)
    best = booster.best_iteration
    edges = _edges(db)
    scored = frame["split"].isin(["val", "test"]).to_numpy()
    prob = np.full(len(frame), np.nan, dtype=np.float32)
    prob[scored] = booster.predict(frame.loc[scored, names], num_iteration=best)
    edges["prob"] = prob
    edges["label"] = frame["label"].to_numpy()
    val = edges[edges["split"] == "val"].sort_values("ts")
    threshold, val_f1 = best_f1_threshold(val["label"].to_numpy(), val["prob"].to_numpy())
    low, _ = tune_low(val, val["label"].to_numpy(), val["prob"].to_numpy(), threshold)
    later = edges[scored].sort_values("ts").reset_index(drop=True)
    later["flagged"] = later["prob"] >= threshold
    later["flagged_ctx"] = context_flags(later, later["prob"].to_numpy(), threshold, low)
    test = later[later["split"] == "test"].sort_values("edge_id").reset_index(drop=True)
    log.info("model: %d trees, threshold %.4f, low %.4f", best, threshold, low)

    y, p = test["label"].to_numpy(), test["prob"].to_numpy()
    flagged, ctx, body = test["flagged"].to_numpy(), test["flagged_ctx"].to_numpy(), ~test["in_tail"].to_numpy()
    tp = int(np.sum(flagged & (y == 1)))
    model = {
        "name": "early_gbt", "threshold": threshold, "threshold_low": low, "val_f1": 100 * val_f1,
        "test_f1": 100 * f1_at(y, flagged), "test_f1_no_tail": 100 * f1_at(y[body], flagged[body]),
        "test_f1_ctx": 100 * f1_at(y, ctx), "precision": tp / max(int(flagged.sum()), 1),
        "recall": tp / max(int(y.sum()), 1), "pr_auc": pr_auc(y, p), "n_features": len(names),
        "train_rows": int(((frame["split"] == "train") & (frame["ts"] >= frame["ts"].min() + MOTIF_WINDOW)).sum()),
        "best_iteration": int(best),
    }
    gain = booster.feature_importance("gain")
    features = [{"feature": n, "label": feature_label(n), "gain_share": float(g / gain.sum())}
                for g, n in sorted(zip(gain, names), key=lambda item: -item[0])]

    reasons = top_reasons(booster, frame.set_index("edge_id").loc[test.loc[ctx, "edge_id"]].reset_index(), names)
    _write(out, "early_scores", test.assign(prob=test["prob"].astype(np.float32)))
    _write(out, "early_reasons", reasons)

    metrics = json.loads((artifacts / "metrics.json").read_text(encoding="utf-8"))
    cutoff = int(metrics["tail_cutoff_ts"])
    start, end = int(test["ts"].min()), int(test["ts"].max())
    window_start = start - start % 86400
    gnn = pq.read_table(artifacts / "scores.parquet", filters=[("model", "=", GNN), ("flagged", "=", True)],
                        columns=["edge_id"]).to_pandas()
    alerts = {
        "early_gbt": (test[test["flagged"]], True),
        "early_ctx": (test[test["flagged_ctx"]], True),
        GNN: (edges.merge(gnn, on="edge_id"), False),
    }
    patterns = pq.read_table(artifacts / "patterns.parquet").to_pandas().merge(edges, on="edge_id")
    first = patterns.groupby("pattern_id")["ts"].transform("min")
    subsets = {
        "all": (patterns[first >= window_start], end, None),
        "no_tail": (patterns[(first >= window_start) & (first < cutoff) & (patterns["ts"] < cutoff)],
                    int(test.loc[test["ts"] < cutoff, "ts"].max()), cutoff),
    }
    rows, summary = [], []
    for subset, (pats, end_ts, limit) in subsets.items():
        days = ((limit or end) - window_start) / 86400
        for scorer, (frame_alerts, causal) in alerts.items():
            a = frame_alerts if limit is None else frame_alerts[frame_alerts["ts"] < limit]
            result = replay(pats, a, scorer, subset, end_ts)
            rows.append(result)
            for cadence in CADENCES:
                for criterion in CRITERIA:
                    part = result[(result["cadence"] == cadence) & (result["criterion"] == criterion)]
                    summary.append(summarise(part, len(a) / days, causal, caught_at_start(result, criterion)))
    earliness = pd.concat(rows, ignore_index=True)
    _write(out, "earliness", earliness)
    log.info("replay: %d patterns in the test window", subsets["all"][0]["pattern_id"].nunique())

    hubs = set(db.execute("SELECT acct FROM hubs").fetchnumpy()["acct"].tolist())
    ctx_alerts = test[test["flagged_ctx"]]
    rings, ring_edges = build_rings(ctx_alerts, hubs)
    rings = match_patterns(rings, ring_edges, patterns[["pattern_id", "type", "edge_id"]].drop_duplicates())
    pattern_accounts = set(patterns["u"]) | set(patterns["v"])
    watch, precision, base = watchlist(rings, ring_edges, ctx_alerts, edges[edges["ts"] <= end], hubs,
                                       pattern_accounts)
    _write(out, "early_rings", rings)
    _write(out, "early_ring_edges", ring_edges)
    _write(out, "early_watchlist", watch)

    report = {
        "schema_version": 1, "model": model, "features": features, "summary": summary,
        "rings": {"n_rings": int(len(rings)), "matched": int(rings["matched_pattern_id"].notna().sum()),
                  "watchlist_precision": precision, "watchlist_base_rate": base},
        "window": {"start_ts": start, "end_ts": end}, "tail_cutoff_ts": cutoff,
    }
    (out / "early.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    db.close()
    errors = validate_early(out)
    if errors:
        raise ValueError("early artifacts failed validation: " + "; ".join(errors))
    log.info("done in %.0f s", time.time() - started)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("--work", type=Path, default=Path(".mulenet/early"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--same-minute", action="store_true")
    parser.add_argument("--drop", default="", help="comma-separated feature names")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    build(args.artifacts, args.work, args.out, args.same_minute, tuple(filter(None, args.drop.split(","))))


if __name__ == "__main__":
    main()
