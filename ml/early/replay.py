"""Earliness benchmark: replay the test window in time order and record when each pattern is first alerted."""

from __future__ import annotations

import numpy as np
import pandas as pd

CADENCES = ("realtime", "hourly", "daily", "end_of_window")
CRITERIA = ("edge", "account")
BOOTSTRAP = 1000
COLUMNS = ["scorer", "cadence", "criterion", "subset", "pattern_id", "type", "start_ts", "end_ts", "n_transfers",
           "n_accounts", "usd_total", "caught", "detect_ts", "lead_hours", "transfers_at_alert", "accounts_at_alert",
           "usd_at_alert"]


def delivered(first_alert: float, cadence: str, end_ts: int) -> float:
    """When an alert raised by a transfer at `first_alert` reaches an analyst."""
    if np.isnan(first_alert):
        return np.nan
    if cadence == "realtime":
        return first_alert
    if cadence == "hourly":
        return min((first_alert // 3600 + 1) * 3600, float(end_ts))
    if cadence == "daily":
        return min((first_alert // 86400 + 1) * 86400, float(end_ts))
    return float(end_ts)


def first_alerts(patterns: pd.DataFrame, alerts: pd.DataFrame, criterion: str) -> pd.Series:
    """First raw alert time per pattern.

    patterns: pattern_id, edge_id, ts, u, v (only the pattern transfers being evaluated).
    alerts: edge_id, ts, u, v (alerted transfers).
    """
    if criterion == "edge":
        hit = patterns.merge(alerts[["edge_id"]], on="edge_id")
        return hit.groupby("pattern_id")["ts"].min()
    accounts = pd.concat([patterns[["pattern_id", "u"]].rename(columns={"u": "acct"}),
                          patterns[["pattern_id", "v"]].rename(columns={"v": "acct"})]).drop_duplicates()
    start = patterns.groupby("pattern_id")["ts"].min().rename("start")
    touches = pd.concat([alerts[["ts", "u"]].rename(columns={"u": "acct"}),
                         alerts[["ts", "v"]].rename(columns={"v": "acct"})])
    hit = accounts.merge(touches, on="acct").join(start, on="pattern_id")
    hit = hit[hit["ts"] >= hit["start"]]
    return hit.groupby("pattern_id")["ts"].min()


def replay(patterns: pd.DataFrame, alerts: pd.DataFrame, scorer: str, subset: str, end_ts: int) -> pd.DataFrame:
    """One row per pattern, cadence and criterion. `patterns` also carries type and usd."""
    rows = []
    groups = {pid: g.sort_values("ts") for pid, g in patterns.groupby("pattern_id")}
    for criterion in CRITERIA:
        first = first_alerts(patterns, alerts, criterion)
        for cadence in CADENCES:
            for pid, g in groups.items():
                ts = g["ts"].to_numpy()
                detect = delivered(float(first.get(pid, np.nan)), cadence, end_ts)
                caught = not np.isnan(detect)
                done = g[ts <= detect] if caught else g.iloc[0:0]
                rows.append((
                    scorer, cadence, criterion, subset, int(pid), g["type"].iloc[0], int(ts[0]), int(ts[-1]),
                    len(g), int(pd.unique(pd.concat([g["u"], g["v"]])).size), float(g["usd"].sum()), caught,
                    int(detect) if caught else None,
                    (detect - ts[0]) / 3600 if caught else None,
                    len(done) if caught else None,
                    int(pd.unique(pd.concat([done["u"], done["v"]])).size) if caught else None,
                    float(done["usd"].sum()) if caught else None,
                ))
    return pd.DataFrame(rows, columns=COLUMNS)


def caught_at_start(rows: pd.DataFrame, criterion: str) -> set[int]:
    """Patterns whose first alert came in the minute of their own first transfer."""
    first = rows[(rows["cadence"] == "realtime") & (rows["criterion"] == criterion) & rows["caught"]]
    return set(first.loc[first["lead_hours"] == 0, "pattern_id"].astype(int))


def _interval(values: np.ndarray) -> list[float] | None:
    values = values[~np.isnan(values)]
    if not values.size:
        return None
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def summarise(rows: pd.DataFrame, alerts_per_day: float, causal: bool, at_start: set[int]) -> dict:
    """Summary of one scorer, cadence, criterion and subset (design §3)."""
    n = len(rows)
    caught = rows[rows["caught"]]
    rng = np.random.default_rng(0)
    rates, medians = np.empty(BOOTSTRAP), np.empty(BOOTSTRAP)
    is_caught = rows["caught"].to_numpy()
    lead = rows["lead_hours"].to_numpy(dtype=float)
    for i in range(BOOTSTRAP):
        pick = rng.integers(0, n, n)
        rates[i] = is_caught[pick].mean()
        sample = lead[pick][is_caught[pick]]
        medians[i] = np.median(sample) if sample.size else np.nan
    share = caught["transfers_at_alert"] / caught["n_transfers"]
    later = caught[~caught["pattern_id"].isin(at_start)]
    first = rows.iloc[0]
    return {
        "scorer": first["scorer"], "causal": causal, "cadence": first["cadence"],
        "criterion": first["criterion"], "subset": first["subset"],
        "n_patterns": n, "caught": int(len(caught)), "catch_rate": float(len(caught) / n) if n else 0.0,
        "catch_rate_ci": _interval(rates),
        "median_lead_hours": float(caught["lead_hours"].median()) if len(caught) else None,
        "median_lead_ci": _interval(medians) if len(caught) else None,
        "caught_at_start": int(caught["pattern_id"].isin(at_start).sum()),
        "median_lead_hours_later": float(later["lead_hours"].median()) if len(later) else None,
        "median_transfer_share": float(share.median()) if len(caught) else None,
        "median_accounts_at_alert": float(caught["accounts_at_alert"].median()) if len(caught) else None,
        "usd_before_share": float(caught["usd_at_alert"].sum() / caught["usd_total"].sum())
        if len(caught) and caught["usd_total"].sum() > 0 else None,
        "caught_within_24h": float((rows["lead_hours"].astype(float) <= 24).sum() / n) if n else 0.0,
        "alerts_per_day": alerts_per_day,
    }
