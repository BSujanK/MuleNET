"""Early-warning model: LightGBM on causal features, the context rule and per-alert reasons."""

from __future__ import annotations

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import CATEGORICAL, MOTIF_WINDOW

CONTEXT_WINDOW = 72 * 3600
PARAMS = {
    "objective": "binary",
    "learning_rate": 0.03,
    "num_leaves": 15,
    "min_data_in_leaf": 500,
    "lambda_l2": 10.0,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "metric": "average_precision",
    "seed": 0,
    "deterministic": True,
    "num_threads": 4,
    "verbose": -1,
}
MAX_ROUNDS = 2000
EARLY_STOP = 100


def load_frame(db: duckdb.DuckDBPyConnection, names: list[str]) -> pd.DataFrame:
    frame = db.execute(f"SELECT edge_id, label, split, in_tail, ts, {', '.join(names)} FROM feat ORDER BY edge_id").df()
    for name in (n for n in CATEGORICAL if n in names):
        frame[name] = frame[name].astype("category")
    return frame


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Threshold maximising F1, searched over the distinct scores of the positive class and its neighbours."""
    order = np.argsort(-p, kind="stable")
    ys, ps = y[order], p[order]
    tp = np.cumsum(ys)
    k = np.arange(1, len(ys) + 1)
    f1 = 2 * tp / (k + ys.sum())
    last_of_tie = np.r_[ps[1:] != ps[:-1], True]
    f1 = np.where(last_of_tie, f1, -1)
    i = int(np.argmax(f1))
    return float(ps[i]), float(f1[i])


def f1_at(y: np.ndarray, flagged: np.ndarray) -> float:
    tp = float(np.sum(flagged & (y == 1)))
    denom = float(np.sum(flagged)) + float(np.sum(y == 1))
    return 2 * tp / denom if denom else 0.0


def pr_auc(y: np.ndarray, p: np.ndarray) -> float:
    order = np.argsort(-p, kind="stable")
    ys = y[order]
    tp = np.cumsum(ys)
    precision = tp / np.arange(1, len(ys) + 1)
    return float(np.sum(precision * ys) / max(ys.sum(), 1))


def train(frame: pd.DataFrame, names: list[str]) -> lgb.Booster:
    """Fit on train days after the first 72 hours, whose windows lack full history; early-stop on validation."""
    warm = frame["ts"] >= frame["ts"].min() + MOTIF_WINDOW
    tr, va = (frame["split"] == "train") & warm, frame["split"] == "val"
    categorical = [name for name in CATEGORICAL if name in names]
    dtrain = lgb.Dataset(frame.loc[tr, names], frame.loc[tr, "label"], categorical_feature=categorical)
    dval = lgb.Dataset(frame.loc[va, names], frame.loc[va, "label"], reference=dtrain)
    return lgb.train(PARAMS, dtrain, MAX_ROUNDS, valid_sets=[dval],
                     callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])


def context_flags(edges: pd.DataFrame, prob: np.ndarray, threshold: float, low: float) -> np.ndarray:
    """Alert below the threshold when either account had a primary alert in the previous 72 hours.

    `edges` holds edge_id, ts, u, v for one contiguous time span; primary alerts do not cascade.
    """
    primary = prob >= threshold
    candidate = (~primary) & (prob >= low)
    flags = primary.copy()
    if not candidate.any() or not primary.any():
        return flags
    alerts = pd.concat([
        edges.loc[primary, ["ts", "u"]].rename(columns={"u": "acct"}),
        edges.loc[primary, ["ts", "v"]].rename(columns={"v": "acct"}),
    ])
    db = duckdb.connect()
    db.register("alerts", alerts)
    db.register("cand", edges.loc[candidate, ["edge_id", "ts", "u", "v"]])
    hit = db.execute(f"""
        SELECT c.edge_id FROM cand c JOIN alerts a ON a.acct = c.u AND a.ts BETWEEN c.ts - {CONTEXT_WINDOW} AND c.ts - 1
        UNION
        SELECT c.edge_id FROM cand c JOIN alerts a ON a.acct = c.v AND a.ts BETWEEN c.ts - {CONTEXT_WINDOW} AND c.ts - 1
    """).fetchnumpy()["edge_id"]
    db.close()
    flags |= edges["edge_id"].isin(hit).to_numpy()
    return flags


def tune_low(edges: pd.DataFrame, y: np.ndarray, prob: np.ndarray, threshold: float) -> tuple[float, float]:
    """Lower threshold for the context rule, chosen on validation F1; returns (low, f1)."""
    best = (threshold, f1_at(y, prob >= threshold))
    for factor in (0.8, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1):
        low = threshold * factor
        score = f1_at(y, context_flags(edges, prob, threshold, low))
        if score > best[1]:
            best = (low, score)
    return best


def top_reasons(booster: lgb.Booster, rows: pd.DataFrame, names: list[str], k: int = 3) -> pd.DataFrame:
    """Top-k positive feature contributions per row, as (edge_id, rank, feature, value, contribution)."""
    contrib = booster.predict(rows[names], pred_contrib=True)[:, :-1]
    out = []
    for i, edge_id in enumerate(rows["edge_id"].to_numpy()):
        order = np.argsort(-contrib[i])[:k]
        for rank, j in enumerate(order, start=1):
            if contrib[i, j] <= 0:
                break
            value = rows[names[j]].iloc[i]
            numeric = float(value) if not isinstance(value, str) and pd.notna(value) and names[j] not in CATEGORICAL else np.nan
            out.append((int(edge_id), rank, names[j], numeric, float(contrib[i, j])))
    return pd.DataFrame(out, columns=["edge_id", "rank", "feature", "value", "contribution"])
