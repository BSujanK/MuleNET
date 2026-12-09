"""Causality of the early-warning features and the replay arithmetic."""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ml.early.features import build_features, load_transfers
from ml.early.model import context_flags
from ml.early.replay import caught_at_start, replay, summarise
from ml.early.rings import build_rings, match_patterns

HOUR = 3600


def _transfers(rows: list[tuple[int, str, str, str]]) -> pa.Table:
    """rows: (hour, sender, receiver, split); amounts in US dollars follow from the row, ids in time order."""
    amounts = [100.0 + h + 10 * ord(s[0]) + ord(r[0]) for h, s, r, _ in rows]
    data = {
        "edge_id": list(range(len(rows))),
        "ts": [h * HOUR for h, *_ in rows],
        "from_acct": [s for _, s, _, _ in rows], "from_bank": ["B"] * len(rows),
        "to_acct": [r for _, _, r, _ in rows], "to_bank": ["B"] * len(rows),
        "amount_paid": amounts, "pay_cur": ["US Dollar"] * len(rows),
        "amount_recv": amounts, "recv_cur": ["US Dollar"] * len(rows),
        "pay_format": ["ACH"] * len(rows), "is_laundering": [0] * len(rows),
        "split": [sp for *_, sp in rows], "in_tail": [False] * len(rows),
    }
    return pa.table(data)


GRAPH = [
    (0, "s", "a", "train"), (1, "s", "b", "train"), (2, "a", "d", "train"), (3, "x", "y", "train"),
    (10, "b", "d", "test"), (11, "d", "s", "test"), (12, "y", "x", "test"), (13, "a", "s", "test"),
    (14, "s", "d", "test"), (20, "d", "a", "test"), (30, "b", "s", "test"), (31, "s", "b", "test"),
]


def _features(tmp_path, rows) -> pd.DataFrame:
    path = tmp_path / f"tx{len(rows)}.parquet"
    pq.write_table(_transfers(rows), path)
    db = duckdb.connect()
    load_transfers(db, str(path))
    names = build_features(db)
    return db.execute(f"SELECT edge_id, {', '.join(names)} FROM feat ORDER BY edge_id").df().set_index("edge_id")


@pytest.mark.parametrize("cut", [5, 8, 10])
def test_later_transfers_never_change_earlier_features(tmp_path, cut):
    full = _features(tmp_path, GRAPH)
    prefix = _features(tmp_path, GRAPH[:cut])
    pd.testing.assert_frame_equal(full.loc[prefix.index], prefix, check_dtype=False)


SAME_MINUTE = [(0, "s", "a", "train"), (5, "a", "s", "test"), (5, "s", "m", "test"), (5, "m", "a", "test")]


def test_transfers_in_the_same_minute_do_not_see_each_other(tmp_path):
    full = _features(tmp_path, SAME_MINUTE)
    for i in (1, 2, 3):
        (tmp_path / str(i)).mkdir()
        alone = _features(tmp_path / str(i), [SAME_MINUTE[0], SAME_MINUTE[i]])
        pd.testing.assert_series_equal(full.loc[i], alone.loc[1], check_names=False, check_dtype=False)


def test_motifs_count_cycles_and_scatter_gather(tmp_path):
    f = _features(tmp_path, GRAPH)
    assert f.loc[5, "cycle3_72h"] == 2  # d -> s closes s -> a -> d -> s and s -> b -> d -> s
    assert f.loc[4, "sg_peers_72h"] == 1  # b -> d while a passed s's money to d
    assert f.loc[6, "recip_72h"] == 1  # y -> x after x -> y
    assert f.loc[7, "s_since_in_h"] == 13  # a last received money from s at hour 0
    assert np.isnan(f.loc[0, "s_since_in_h"])


def _pattern() -> pd.DataFrame:
    return pd.DataFrame({
        "pattern_id": [7] * 4, "type": ["FAN-OUT"] * 4, "edge_id": [1, 2, 3, 4],
        "ts": [0, 2 * HOUR + 600, 30 * HOUR, 50 * HOUR], "u": ["p"] * 4, "v": ["q1", "q2", "q3", "q4"],
        "usd": [10.0, 20.0, 30.0, 40.0],
    })


def test_replay_records_detection_for_every_cadence():
    alerts = pd.DataFrame({"edge_id": [2], "ts": [2 * HOUR + 600], "u": ["p"], "v": ["q2"]})
    rows = replay(_pattern(), alerts, "early_gbt", "all", end_ts=100 * HOUR)
    edge = rows[rows["criterion"] == "edge"].set_index("cadence")
    assert edge.loc["realtime", "lead_hours"] == pytest.approx(2 + 1 / 6)
    assert edge.loc["hourly", "detect_ts"] == 3 * HOUR
    assert edge.loc["daily", "transfers_at_alert"] == 2
    assert edge.loc["daily", "usd_at_alert"] == 30.0
    assert edge.loc["end_of_window", "accounts_at_alert"] == 5
    assert edge.loc["realtime", "n_accounts"] == 5


def test_account_criterion_uses_alerts_on_pattern_accounts_after_start():
    alerts = pd.DataFrame({"edge_id": [99, 98], "ts": [-HOUR, 5 * HOUR], "u": ["p", "z"], "v": ["z", "q1"]})
    rows = replay(_pattern(), alerts, "early_gbt", "all", end_ts=100 * HOUR)
    account = rows[(rows["criterion"] == "account") & (rows["cadence"] == "realtime")].iloc[0]
    assert account["detect_ts"] == 5 * HOUR
    assert not rows[rows["criterion"] == "edge"]["caught"].any()


def test_summary_counts_uncaught_patterns():
    caught = replay(_pattern(), pd.DataFrame({"edge_id": [1], "ts": [0], "u": ["p"], "v": ["q1"]}),
                    "early_gbt", "all", 100 * HOUR)
    missed = caught.copy()
    missed["pattern_id"] = 8
    missed[["caught", "detect_ts", "lead_hours", "transfers_at_alert", "accounts_at_alert", "usd_at_alert"]] = \
        [False, None, None, None, None, None]
    rows = pd.concat([caught, missed])
    rows = rows[(rows["cadence"] == "realtime") & (rows["criterion"] == "edge")]
    summary = summarise(rows, alerts_per_day=3.0, causal=True, at_start={7})
    assert (summary["n_patterns"], summary["caught"], summary["catch_rate"]) == (2, 1, 0.5)
    assert summary["median_lead_hours"] == 0.0
    assert summary["caught_within_24h"] == 0.5
    assert summary["usd_before_share"] == pytest.approx(0.1)


def test_delivery_never_falls_after_the_window_end():
    alerts = pd.DataFrame({"edge_id": [4], "ts": [50 * HOUR], "u": ["p"], "v": ["q4"]})
    rows = replay(_pattern(), alerts, "early_gbt", "all", end_ts=50 * HOUR + 600)
    edge = rows[rows["criterion"] == "edge"].set_index("cadence")
    assert edge.loc["hourly", "detect_ts"] == 50 * HOUR + 600
    assert edge.loc["daily", "detect_ts"] == 50 * HOUR + 600


def test_summary_separates_patterns_caught_on_their_first_transfer():
    second = _pattern().assign(pattern_id=8, edge_id=[11, 12, 13, 14])
    alerts = pd.DataFrame({"edge_id": [1, 13], "ts": [0, 30 * HOUR], "u": ["p", "p"], "v": ["q1", "q3"]})
    rows = replay(pd.concat([_pattern(), second]), alerts, "early_gbt", "all", 100 * HOUR)
    assert caught_at_start(rows, "edge") == {7}
    hourly = rows[(rows["cadence"] == "hourly") & (rows["criterion"] == "edge")]
    summary = summarise(hourly, 1.0, True, at_start=caught_at_start(rows, "edge"))
    assert summary["caught_at_start"] == 1
    assert summary["median_lead_hours_later"] == 31.0


def test_rings_skip_hubs_and_match_patterns_by_overlap():
    alerts = pd.DataFrame({"edge_id": [1, 2, 3, 4], "ts": [5, 6, 7, 8], "u": ["a", "b", "h", "x"],
                           "v": ["b", "c", "a", "y"], "usd": [1.0] * 4, "prob": [0.9] * 4})
    rings, ring_edges = build_rings(alerts, hubs={"h"})
    assert rings[["ring_id", "n_accounts", "n_edges"]].values.tolist() == [[1, 3, 2]]
    assert ring_edges["edge_id"].tolist() == [1, 2]
    patterns = pd.DataFrame({"pattern_id": [3, 3, 3], "type": ["STACK"] * 3, "edge_id": [1, 2, 9]})
    matched = match_patterns(rings, ring_edges, patterns).iloc[0]
    assert (matched["matched_pattern_id"], matched["overlap"]) == (3, pytest.approx(2 / 3))


def test_context_rule_lowers_the_bar_only_near_recent_alerts():
    edges = pd.DataFrame({"edge_id": [1, 2, 3, 4, 5], "ts": [0, HOUR, 80 * HOUR, 2 * HOUR, 3 * HOUR],
                          "u": ["a", "z", "z", "y", "w"], "v": ["b", "a", "a", "b", "q"]})
    prob = np.array([0.9, 0.5, 0.5, 0.1, 0.5])
    flags = context_flags(edges, prob, threshold=0.8, low=0.4)
    assert flags.tolist() == [True, True, False, False, False]


def test_context_rule_ignores_alerts_from_the_same_minute():
    edges = pd.DataFrame({"edge_id": [1, 2], "ts": [HOUR, HOUR], "u": ["a", "a"], "v": ["b", "c"]})
    flags = context_flags(edges, np.array([0.9, 0.5]), threshold=0.8, low=0.4)
    assert flags.tolist() == [True, False]
