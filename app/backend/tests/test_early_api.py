from collections import defaultdict
import json
from pathlib import Path
import re
import shutil
import sqlite3
from threading import Thread

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from app.backend.cases import CaseStore, CaseStoreError, ring_key
from app.backend.main import app, create_service, timeline_rings
from app.backend.models import MatchedPattern
from app.backend.narrative import draft_narrative
from app.backend.store import Store
from ml.early.contract import EARLY_FILES, validate_early

FIXTURES = Path(__file__).resolve().parents[3] / "artifacts" / "fixtures"
EARLY = json.loads((FIXTURES / "early.json").read_text())
WINDOW = EARLY["window"]


@pytest.fixture
def client():
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MULENET_ARTIFACTS", str(FIXTURES))
        with TestClient(app, raise_server_exceptions=False) as test_client:
            yield test_client


def rows(name, folder=FIXTURES):
    return pq.read_table(folder / f"{name}.parquet").to_pylist()


def key(row, side):
    return f"{row[f'{side}_bank']}:{row[f'{side}_acct']}"


def ring_edges_by_ring():
    grouped = defaultdict(set)
    for row in rows("early_ring_edges"):
        grouped[row["ring_id"]].add(row["edge_id"])
    return grouped


def collect_rings(client, sort, limit, **filters):
    found, cursor = [], None
    while True:
        params = {"sort": sort, "limit": limit, **filters}
        if cursor is not None:
            params["cursor"] = cursor
        response = client.get("/api/early/rings", params=params)
        assert response.status_code == 200
        page = response.json()
        found.extend(page["items"])
        cursor = page["next_cursor"]
        if cursor is None:
            return found
        assert len(page["items"]) == limit
        assert len(found) < 1000


def test_summary_is_early_json_as_stored(client):
    response = client.get("/api/early/summary")
    assert response.status_code == 200
    assert response.json() == EARLY


def test_patterns_default_to_context_scorer_hourly_edge_all(client):
    response = client.get("/api/early/patterns")
    assert response.status_code == 200
    expected = sorted(
        (r for r in rows("earliness") if (r["scorer"], r["cadence"], r["criterion"], r["subset"])
         == ("early_ctx", "hourly", "edge", "all")),
        key=lambda r: (r["start_ts"], r["pattern_id"]),
    )
    assert expected and response.json() == expected


def test_patterns_filter_by_each_combination(client):
    response = client.get("/api/early/patterns", params={
        "scorer": "mega_pna_ens", "cadence": "daily", "criterion": "account", "subset": "no_tail",
    })
    got = response.json()
    assert got and {(r["scorer"], r["cadence"], r["criterion"], r["subset"]) for r in got} == {
        ("mega_pna_ens", "daily", "account", "no_tail"),
    }
    assert [r["start_ts"] for r in got] == sorted(r["start_ts"] for r in got)


@pytest.mark.parametrize("query", [
    "scorer=gnn", "cadence=weekly", "criterion=pair", "subset=head",
])
def test_patterns_reject_values_outside_the_enums(client, query):
    response = client.get(f"/api/early/patterns?{query}")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_request"


def expected_timeline(at):
    transactions = {r["edge_id"]: r for r in rows("transactions")}
    alerted = {r["edge_id"] for r in rows("early_scores") if r["flagged_ctx"]}
    so_far = {edge for edge in alerted if transactions[edge]["ts"] <= at}
    final_ring = {edge: ring_id for ring_id, edges in ring_edges_by_ring().items() for edge in edges}
    edges = sorted(edge for edge in so_far if edge in final_ring)
    accounts = {a: i for i, a in enumerate(sorted(
        {key(transactions[e], side) for e in edges for side in ("from", "to")}))}
    graph = coo_matrix(([1] * len(edges), (
        [accounts[key(transactions[e], "from")] for e in edges], [accounts[key(transactions[e], "to")] for e in edges],
    )), shape=(len(accounts), len(accounts)))
    _, label = connected_components(graph, directed=False)
    members = defaultdict(list)
    for edge in edges:
        members[label[accounts[key(transactions[edge], "from")]]].append(edge)
    rings = {}
    for group in members.values():
        n_accounts = len({key(transactions[e], side) for e in group for side in ("from", "to")})
        if n_accounts >= 3:
            times = [transactions[e]["ts"] for e in group]
            rings[(final_ring[group[0]], min(times))] = (len(group), max(times), n_accounts)
    return len(so_far), rings


def timeline_rows(timeline):
    return {(r["ring_id"], r["first_alert_ts"]): (r["n_edges"], r["last_ts"], r["n_accounts"])
            for r in timeline["rings"]}


def test_timeline_defaults_to_window_end_and_counts_every_alert(client):
    timeline = client.get("/api/early/timeline").json()
    alerts, rings = expected_timeline(WINDOW["end_ts"])
    assert timeline["at"] == WINDOW["end_ts"]
    assert timeline["alerts"] == alerts == sum(r["flagged_ctx"] for r in rows("early_scores"))
    assert timeline_rows(timeline) == rings
    stored = {r["ring_id"]: r for r in rows("early_rings")}
    assert {r["ring_id"] for r in timeline["rings"]} == {i for i, r in stored.items() if r["n_accounts"] >= 3}
    for ring in timeline["rings"]:
        assert ring["usd"] == pytest.approx(stored[ring["ring_id"]]["usd_total"])
        assert ring["n_accounts"] == stored[ring["ring_id"]]["n_accounts"]
        assert ring["matched_type"] == stored[ring["ring_id"]]["matched_type"]
    assert [(-r["formed_ts"], r["ring_id"], r["first_alert_ts"]) for r in timeline["rings"]] == sorted(
        (-r["formed_ts"], r["ring_id"], r["first_alert_ts"]) for r in timeline["rings"]
    )


def test_timeline_hourly_covers_the_whole_window_with_zeros(client):
    hourly = client.get("/api/early/timeline?at=" + str(WINDOW["start_ts"])).json()["hourly"]
    assert [h["ts"] for h in hourly] == list(range(
        WINDOW["start_ts"] // 3600 * 3600, (WINDOW["end_ts"] // 3600 + 1) * 3600, 3600,
    ))
    ts = {r["edge_id"]: r["ts"] for r in rows("transactions")}
    flagged = [ts[r["edge_id"]] for r in rows("early_scores") if r["flagged_ctx"]]
    for bucket in hourly:
        assert bucket["alerts"] == sum(bucket["ts"] <= t < bucket["ts"] + 3600 for t in flagged)
    assert any(bucket["alerts"] == 0 for bucket in hourly)


def test_timeline_at_window_start_midpoint_and_end_match_the_alerts_so_far(client):
    ts = {r["edge_id"]: r["ts"] for r in rows("transactions")}
    alerted = sorted(ts[r["edge_id"]] for r in rows("early_scores") if r["flagged_ctx"])
    midpoint = alerted[len(alerted) // 2]
    for at in (WINDOW["start_ts"], midpoint, WINDOW["end_ts"]):
        timeline = client.get("/api/early/timeline", params={"at": at}).json()
        alerts, rings = expected_timeline(at)
        assert timeline["at"] == at and timeline["alerts"] == alerts
        assert timeline_rows(timeline) == rings
    assert 0 < len(expected_timeline(midpoint)[1]) < len(expected_timeline(WINDOW["end_ts"])[1])


def ring_alert_times(ring_id):
    transactions = {r["edge_id"]: r for r in rows("transactions")}
    return sorted((transactions[e]["ts"], e, key(transactions[e], "from"), key(transactions[e], "to"))
                  for e in ring_edges_by_ring()[ring_id])


def test_timeline_leaves_out_a_ring_that_spans_only_two_accounts_so_far(client):
    (first, _, _, _), (second, _, _, _) = ring_alert_times(0)[:2]
    assert second > first
    before = client.get("/api/early/timeline", params={"at": second - 1}).json()
    assert 0 not in {r["ring_id"] for r in before["rings"]}
    after = {r["ring_id"]: r for r in client.get("/api/early/timeline", params={"at": second}).json()["rings"]}
    assert (after[0]["n_accounts"], after[0]["n_edges"], after[0]["formed_ts"]) == (3, 2, second)


def test_timeline_shows_only_the_formed_part_of_a_ring_until_its_fragments_join(client):
    alerts = ring_alert_times(3)
    formed, joined = alerts[1][0], alerts[3][0]
    assert formed < alerts[2][0] < joined
    apart = [r for r in client.get("/api/early/timeline", params={"at": joined - 1}).json()["rings"]
             if r["ring_id"] == 3]
    assert [(r["n_accounts"], r["n_edges"], r["formed_ts"]) for r in apart] == [(3, 2, formed)]
    together = [r for r in client.get("/api/early/timeline", params={"at": joined}).json()["rings"]
                if r["ring_id"] == 3]
    assert [(r["n_accounts"], r["n_edges"], r["formed_ts"]) for r in together] == [(5, 4, formed)]


def alert(ts, src, dst, ring_id=1):
    return {"ring_id": ring_id, "edge_id": ts, "ts": ts, "src": src, "dst": dst, "prob": 0.5, "usd": 1.0}


def test_a_group_is_formed_when_a_transfer_first_gives_it_three_accounts():
    rings = timeline_rings([alert(10, "a", "b"), alert(20, "b", "c"), alert(30, "c", "a")])
    assert [(r["n_accounts"], r["n_edges"], r["formed_ts"], r["first_alert_ts"], r["last_ts"]) for r in rings] == [
        (3, 3, 20, 10, 30),
    ]


def test_unjoined_fragments_are_separate_rows_with_the_same_ring_id():
    edges = [alert(10, "a", "b"), alert(20, "b", "c"), alert(30, "x", "y"), alert(40, "y", "z")]
    rings = timeline_rings(edges)
    assert [(r["ring_id"], r["formed_ts"], r["n_accounts"]) for r in rings] == [(1, 40, 3), (1, 20, 3)]


def test_merged_fragments_keep_the_earliest_formed_time_of_the_parts_already_formed():
    edges = [alert(10, "a", "b"), alert(20, "b", "c"), alert(30, "x", "y"), alert(40, "y", "z"), alert(50, "c", "x")]
    assert [(r["formed_ts"], r["n_accounts"], r["n_edges"]) for r in timeline_rings(edges)] == [(20, 6, 5)]


def test_merging_two_pairs_forms_the_group_at_the_merge_transfer():
    edges = [alert(10, "a", "b"), alert(20, "x", "y"), alert(30, "b", "x")]
    assert [(r["formed_ts"], r["n_accounts"]) for r in timeline_rings(edges)] == [(30, 4)]


@pytest.mark.parametrize("at", [WINDOW["start_ts"] - 1, WINDOW["end_ts"] + 1])
def test_timeline_outside_the_window_is_a_400(client, at):
    response = client.get("/api/early/timeline", params={"at": at})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_request"


def test_rings_default_to_newest_first_with_status_new(client):
    items = client.get("/api/early/rings").json()["items"]
    stored = {r["ring_id"]: r for r in rows("early_rings")}
    assert {r["ring_id"] for r in items} == set(stored)
    assert [(-r["first_alert_ts"], r["ring_id"]) for r in items] == sorted(
        (-r["first_alert_ts"], r["ring_id"]) for r in items
    )
    assert {r["status"] for r in items} == {"new"}
    first = items[0]
    assert first["usd"] == stored[first["ring_id"]]["usd_total"]
    assert first["max_prob"] == stored[first["ring_id"]]["max_prob"]


@pytest.mark.parametrize("sort,field,has_ties", [
    ("first_alert", "first_alert_ts", False), ("usd", "usd", False), ("size", "n_accounts", True),
    ("risk", "max_prob", False),
])
def test_rings_paginate_through_ties_without_gaps_or_duplicates(client, sort, field, has_ties):
    found = collect_rings(client, sort, 3)
    assert found == collect_rings(client, sort, 500)
    assert len({r["ring_id"] for r in found}) == len(found) == len(rows("early_rings"))
    assert [(-r[field], r["ring_id"]) for r in found] == sorted((-r[field], r["ring_id"]) for r in found)
    assert (len({r[field] for r in found}) < len(found)) == has_ties


def test_rings_filter_by_case_status_and_keep_cursors_valid_when_cases_change(client):
    ring_ids = [r["ring_id"] for r in collect_rings(client, "size", 500)]
    target, other = ring_ids[0], ring_ids[1]
    client.post(f"/api/cases/{target}/events", json={"analyst": "a", "action": "status", "status": "investigating"})
    investigating = client.get("/api/early/rings?status=investigating").json()["items"]
    assert [r["ring_id"] for r in investigating] == [target]
    new = {r["ring_id"] for r in client.get("/api/early/rings?status=new").json()["items"]}
    assert new == set(ring_ids) - {target}
    assert client.get("/api/early/rings?status=closed_confirmed").json()["items"] == []

    first = client.get("/api/early/rings?sort=size&limit=2").json()
    client.post(f"/api/cases/{other}/events", json={"analyst": "a", "action": "status", "status": "escalated"})
    second = client.get("/api/early/rings", params={"sort": "size", "limit": 2, "cursor": first["next_cursor"]})
    assert second.status_code == 200
    assert client.get("/api/early/rings?status=maybe").status_code == 400


def test_ring_detail_is_consistent_with_the_fixtures(client):
    stored = {r["ring_id"]: r for r in rows("early_rings")}
    transactions = {r["edge_id"]: r for r in rows("transactions")}
    ring_id = next(i for i, r in stored.items() if r["matched_pattern_id"] is not None and r["n_edges"] > 2
                   and all(transactions[e]["pay_cur"] == "US Dollar" for e in ring_edges_by_ring()[i]))
    response = client.get(f"/api/early/rings/{ring_id}")
    assert response.status_code == 200
    detail = response.json()
    assert set(detail) == {"ring", "accounts", "edges", "growth", "reasons", "watchlist",
                           "matched_pattern", "narrative", "case"}
    ring = stored[ring_id]
    assert detail["ring"]["ring_id"] == ring_id and detail["ring"]["status"] == "new"
    assert detail["ring"]["usd"] == ring["usd_total"] and detail["ring"]["n_edges"] == ring["n_edges"]

    scores = {r["edge_id"]: r for r in rows("early_scores")}
    members = ring_edges_by_ring()[ring_id]
    edges = detail["edges"]
    assert {e["edge_id"] for e in edges} == members
    assert [(e["ts"], e["edge_id"]) for e in edges] == sorted((e["ts"], e["edge_id"]) for e in edges)
    for edge in edges:
        row = transactions[edge["edge_id"]]
        assert (edge["from"], edge["to"]) == (key(row, "from"), key(row, "to"))
        assert edge["prob"] == scores[edge["edge_id"]]["prob"]
        assert edge["flagged"] == scores[edge["edge_id"]]["flagged"]
        assert edge["flagged_ctx"] is True
        assert edge["usd"] == pytest.approx(row["amount_paid"])
    assert sum(e["usd"] for e in edges) == pytest.approx(ring["usd_total"])

    accounts = detail["accounts"]
    assert {a["acct_key"] for a in accounts} == {e["from"] for e in edges} | {e["to"] for e in edges}
    assert len(accounts) == ring["n_accounts"]
    assert sum(a["sent"] for a in accounts) == sum(a["received"] for a in accounts) == len(edges)
    for account in accounts:
        assert account["sent"] == sum(e["from"] == account["acct_key"] for e in edges)
        assert account["received"] == sum(e["to"] == account["acct_key"] for e in edges)

    growth = detail["growth"]
    assert [g["ts"] for g in growth] == [e["ts"] for e in edges]
    assert [g["accounts"] for g in growth] == [
        len({a for e in edges[:i + 1] for a in (e["from"], e["to"])}) for i in range(len(edges))
    ]
    assert [g["usd"] for g in growth] == pytest.approx([sum(e["usd"] for e in edges[:i + 1])
                                                         for i in range(len(edges))])

    assert detail["matched_pattern"] == {
        "id": ring["matched_pattern_id"], "type": ring["matched_type"], "overlap": ring["overlap"],
    }
    watchlist = sorted((r for r in rows("early_watchlist") if r["ring_id"] == ring_id), key=lambda r: r["rank"])
    assert watchlist
    profiles = {r["acct_key"] for r in rows("accounts")}
    assert detail["watchlist"] == [
        {**{k: v for k, v in r.items() if k != "ring_id"}, "has_profile": r["acct_key"] in profiles}
        for r in watchlist
    ]
    assert detail["case"] == {"ring_id": ring_id, "status": "new", "assignee": None, "label": None, "events": []}


def test_ring_edges_and_growth_follow_transfer_time_not_edge_id(tmp_path, monkeypatch):
    folder = tmp_path / "artifacts"
    shutil.copytree(FIXTURES, folder)
    members = sorted(ring_edges_by_ring()[4])
    table = pq.read_table(folder / "transactions.parquet")
    data = table.to_pylist()
    by_id = {r["edge_id"]: r for r in data}
    first, last = by_id[members[0]], by_id[members[-1]]
    first["ts"], last["ts"] = last["ts"], first["ts"]
    pq.write_table(pa.Table.from_pylist(data, schema=table.schema), folder / "transactions.parquet")
    monkeypatch.setenv("MULENET_ARTIFACTS", str(folder))
    with TestClient(app) as client:
        detail = client.get("/api/early/rings/4").json()
    assert [e["edge_id"] for e in detail["edges"]][0] == members[-1]
    assert [e["edge_id"] for e in detail["edges"]][-1] == members[0]
    assert [g["ts"] for g in detail["growth"]] == sorted(g["ts"] for g in detail["growth"])


def test_ring_reasons_are_the_top_five_by_summed_contribution(client):
    labels = {f["feature"]: f["label"] for f in EARLY["features"]}
    ring_id = max((r for r in rows("early_rings")), key=lambda r: r["n_edges"])["ring_id"]
    members = ring_edges_by_ring()[ring_id]
    cited = defaultdict(list)
    for r in rows("early_reasons"):
        if r["edge_id"] in members:
            cited[r["feature"]].append(r)
    expected = sorted(cited, key=lambda f: (-sum(r["contribution"] for r in cited[f]), f))[:5]
    reasons = client.get(f"/api/early/rings/{ring_id}").json()["reasons"]
    assert len(expected) == len(reasons) > 1
    assert [r["feature"] for r in reasons] == expected
    for reason in reasons:
        rs = cited[reason["feature"]]
        assert reason["label"] == labels[reason["feature"]]
        assert reason["n_edges"] == len(rs)
        assert reason["mean_value"] == pytest.approx(sum(r["value"] for r in rs) / len(rs))
        assert reason["mean_contribution"] == pytest.approx(sum(r["contribution"] for r in rs) / len(rs))


def test_transfers_in_currencies_without_a_usd_rate_have_null_usd(client):
    transactions = {r["edge_id"]: r for r in rows("transactions")}
    ring_id = next(ring for ring, edges in ring_edges_by_ring().items()
                   if any(transactions[e]["pay_cur"] != "US Dollar" for e in edges))
    detail = client.get(f"/api/early/rings/{ring_id}").json()
    for edge in detail["edges"]:
        assert (edge["usd"] is None) == (transactions[edge["edge_id"]]["pay_cur"] != "US Dollar")
    assert detail["growth"][-1]["usd"] == pytest.approx(
        sum(e["usd"] or 0 for e in detail["edges"]))


def test_ring_detail_narrative_states_the_ring_facts_and_asks_for_review(client):
    ring = rows("early_rings")[0]
    detail = client.get(f"/api/early/rings/{ring['ring_id']}").json()
    narrative = detail["narrative"]
    assert f"{ring['n_edges']} alerted transfers between {ring['n_accounts']} accounts" in narrative
    assert f"{ring['usd_total']:,.2f} USD-equivalent" in narrative
    assert detail["reasons"][0]["label"] in narrative
    assert all(a["acct_key"] in narrative for a in detail["accounts"])
    assert narrative.endswith("An analyst must review it before filing.")


def test_unknown_and_out_of_range_ring_ids(client):
    for path in ("early/rings/90000", "cases/90000"):
        response = client.get(f"/api/{path}")
        assert response.status_code == 404 and response.json()["error"]["code"] == "not_found"
    event = {"analyst": "a", "action": "note", "note": "x"}
    assert client.post("/api/cases/90000/events", json=event).status_code == 404
    assert client.get(f"/api/early/rings/{2**31}").status_code == 400
    assert client.get(f"/api/cases/{2**31}").status_code == 400


@pytest.mark.parametrize("body", [
    {"action": "note", "note": "x"},
    {"analyst": "", "action": "note", "note": "x"},
    {"analyst": "a" * 65, "action": "note", "note": "x"},
    {"analyst": "a", "action": "delete", "note": "x"},
    {"analyst": "a", "action": "status", "status": "open"},
    {"analyst": "a", "action": "feedback", "label": "maybe"},
    {"analyst": "a", "action": "note", "note": "x" * 2001},
    {"analyst": "a", "action": "status"},
    {"analyst": "a", "action": "feedback"},
    {"analyst": "a", "action": "assign"},
    {"analyst": "a", "action": "note"},
    {"analyst": "a", "action": "note", "note": "x", "ring_id": 1},
])
def test_invalid_case_events_are_a_400_and_store_nothing(client, body):
    response = client.post("/api/cases/0/events", json=body)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_request"
    assert client.get("/api/cases/0").json()["events"] == []


def test_case_event_accepts_the_length_limits(client):
    response = client.post("/api/cases/0/events", json={"analyst": "a" * 64, "action": "note", "note": "x" * 2000})
    assert response.status_code == 201


def test_case_events_append_in_order_and_fold_into_the_case_state(client):
    steps = [
        {"analyst": "mira", "action": "assign", "note": "omar"},
        {"analyst": "omar", "action": "status", "status": "investigating"},
        {"analyst": "omar", "action": "feedback", "label": "false_positive"},
        {"analyst": "omar", "action": "note", "note": "same payer every week"},
        {"analyst": "mira", "action": "status", "status": "closed_false_positive"},
        {"analyst": "mira", "action": "assign", "note": "lena"},
        {"analyst": "lena", "action": "note", "note": "picked up"},
    ]
    for step in steps:
        assert client.post("/api/cases/2/events", json=step).status_code == 201
    case = client.get("/api/cases/2").json()
    assert [e["id"] for e in case["events"]] == sorted(e["id"] for e in case["events"])
    assert [(e["analyst"], e["action"], e["status"], e["label"], e["note"]) for e in case["events"]] == [
        (s["analyst"], s["action"], s.get("status"), s.get("label"), s.get("note")) for s in steps
    ]
    assert all(e["at"].endswith("Z") and len(e["at"]) == 20 for e in case["events"])
    assert (case["status"], case["assignee"], case["label"]) == ("closed_false_positive", "lena", "false_positive")
    assert client.get("/api/early/rings/2").json()["case"] == case
    assert client.get("/api/cases/3").json()["events"] == []
    listed = {r["ring_id"]: r["status"] for r in client.get("/api/early/rings").json()["items"]}
    assert listed[2] == "closed_false_positive" and listed[3] == "new"


def test_posting_a_case_event_returns_the_updated_case(client):
    response = client.post("/api/cases/1/events", json={"analyst": "a", "action": "status", "status": "escalated"})
    assert response.status_code == 201
    assert response.json()["status"] == "escalated"
    assert [e["status"] for e in response.json()["events"]] == ["escalated"]


@pytest.mark.parametrize("method,path", [
    ("put", "/api/cases/0/events"), ("delete", "/api/cases/0/events"), ("patch", "/api/cases/0/events"),
    ("post", "/api/cases/0"), ("put", "/api/cases/0"), ("delete", "/api/cases/0"),
    ("post", "/api/early/rings"), ("post", "/api/early/rings/0"), ("delete", "/api/early/summary"),
    ("post", "/api/early/timeline"), ("post", "/api/transactions"),
])
def test_everything_except_posting_a_case_event_still_answers_405(client, method, path):
    response = getattr(client, method)(path)
    assert response.status_code == 405
    assert response.json() == {"error": {"code": "method_not_allowed", "message": "Method Not Allowed"}}


def test_posting_case_events_leaves_artifacts_untouched(client):
    def snapshot():
        return {path.name: (path.stat().st_mtime_ns, path.read_bytes()) for path in FIXTURES.iterdir()}

    before = snapshot()
    client.post("/api/cases/0/events", json={"analyst": "a", "action": "note", "note": "x"})
    assert snapshot() == before


def test_cors_allows_get_and_post_with_content_type_from_the_frontend_origin(client):
    headers = {"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST",
               "Access-Control-Request-Headers": "content-type"}
    response = client.options("/api/cases/0/events", headers=headers)
    assert response.status_code == 200
    assert {"GET", "POST"} <= set(response.headers["access-control-allow-methods"].split(", "))
    assert "content-type" in response.headers["access-control-allow-headers"].lower()
    assert client.options("/api/cases/0/events", headers={**headers, "Access-Control-Request-Method": "PUT"}
                          ).status_code == 400


@pytest.fixture
def without_early(tmp_path, monkeypatch):
    folder = tmp_path / "artifacts"
    shutil.copytree(FIXTURES, folder)
    (folder / "early_watchlist.parquet").unlink()
    monkeypatch.setenv("MULENET_ARTIFACTS", str(folder))
    return folder


def test_missing_early_file_leaves_the_old_routes_working_and_early_routes_404(without_early, tmp_path):
    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/rings/0").status_code == 200
        assert client.get("/api/transactions").status_code == 200
        calls = [
            client.get("/api/early/summary"), client.get("/api/early/patterns"),
            client.get("/api/early/timeline"), client.get("/api/early/rings"),
            client.get("/api/early/rings/0"), client.get("/api/cases/0"),
            client.post("/api/cases/0/events", json={"analyst": "a", "action": "note", "note": "x"}),
        ]
    for response in calls:
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "early_unavailable"
    assert not (tmp_path / "cases.sqlite").exists()


def test_invalid_early_artifacts_block_startup(tmp_path, monkeypatch):
    folder = tmp_path / "artifacts"
    shutil.copytree(FIXTURES, folder)
    path = folder / "early_scores.parquet"
    table = pq.read_table(path)
    pq.write_table(table.set_column(1, "prob", table["prob"].cast(pa.float64())), path)
    monkeypatch.setenv("MULENET_ARTIFACTS", str(folder))
    with pytest.raises(RuntimeError, match="Early-warning artifact validation failed") as error:
        with TestClient(app):
            pytest.fail("Invalid early artifacts must block startup.")
    assert "early_scores.parquet: column 'prob' has type double, expected float" in str(error.value)


def test_validate_early_accepts_the_fixtures():
    assert validate_early(FIXTURES) == []


def test_validate_early_reports_each_kind_of_breakage(tmp_path):
    folder = tmp_path / "artifacts"
    shutil.copytree(FIXTURES, folder)
    scores = pq.read_table(folder / "early_scores.parquet")
    pq.write_table(scores.drop_columns(["flagged_ctx"]), folder / "early_scores.parquet")
    rings = pq.read_table(folder / "early_rings.parquet")
    pq.write_table(rings.set_column(0, "ring_id", rings["ring_id"].cast(pa.int64())), folder / "early_rings.parquet")
    (folder / "early_watchlist.parquet").unlink()
    early = json.loads((folder / "early.json").read_text())
    del early["model"]["pr_auc"]
    early["window"]["start_ts"] = "soon"
    (folder / "early.json").write_text(json.dumps(early))
    errors = "\n".join(validate_early(folder))
    for expected in (
        "early_scores.parquet: missing column 'flagged_ctx'",
        "early_rings.parquet: column 'ring_id' has type int64, expected int32",
        "early_watchlist.parquet: file is missing",
        "early.json: 'early.model' is missing key 'pr_auc'",
        "early.json: 'early.window.start_ts' has wrong type str",
    ):
        assert expected in errors


def test_validate_early_checks_json_values_once_its_shape_is_right(tmp_path):
    folder = tmp_path / "artifacts"
    shutil.copytree(FIXTURES, folder)
    early = json.loads((folder / "early.json").read_text())
    early["schema_version"] = 2
    early["summary"][0]["cadence"] = "weekly"
    (folder / "early.json").write_text(json.dumps(early))
    errors = validate_early(folder)
    assert "early.json: 'schema_version' must be 1" in errors
    assert any(e.startswith("early.json: 'summary[0].cadence' must be one of") for e in errors)


def test_validate_early_checks_references_between_files(tmp_path):
    folder = tmp_path / "artifacts"
    shutil.copytree(FIXTURES, folder)
    reasons = pq.read_table(folder / "early_reasons.parquet")
    changed = reasons.set_column(2, "feature", pa.array(["mystery"] * len(reasons)))
    pq.write_table(changed, folder / "early_reasons.parquet")
    edges = pq.read_table(folder / "early_ring_edges.parquet")
    pq.write_table(edges.set_column(0, "ring_id", pa.array([99] * len(edges), type=pa.int32())),
                   folder / "early_ring_edges.parquet")
    errors = "\n".join(validate_early(folder))
    assert "early_reasons.parquet: " in errors and "feature values not in early.json features" in errors
    assert "early_ring_edges.parquet: " in errors and "ring_id values not in early_rings.parquet" in errors


def test_validate_early_covers_every_early_file_name():
    assert set(EARLY_FILES) == {f"{name}.parquet" for name in (
        "early_scores", "early_reasons", "early_rings", "early_ring_edges", "early_watchlist", "earliness",
    )} | {"early.json"}


def test_usd_equivalent_uses_median_ratio_of_transfers_received_in_dollars(tmp_path):
    folder = tmp_path / "artifacts"
    shutil.copytree(FIXTURES, folder)
    table = pq.read_table(folder / "transactions.parquet")
    data = table.to_pylist()
    euros = [r for r in data if r["pay_cur"] == "Euro"][:3]
    for row, ratio in zip(euros, (1.0, 1.2, 1.5), strict=True):
        row["recv_cur"], row["amount_recv"] = "US Dollar", row["amount_paid"] * ratio
    pq.write_table(pa.Table.from_pylist(data, schema=table.schema), folder / "transactions.parquet")
    with Store.open(folder) as store:
        usd = {r["edge_id"]: r["usd"] for r in store.rows("SELECT * FROM edge_usd")}
    euro = next(r for r in data if r["pay_cur"] == "Euro")
    dollar = next(r for r in data if r["pay_cur"] == "US Dollar")
    yen = next(r for r in data if r["pay_cur"] == "Yen")
    assert usd[euro["edge_id"]] == pytest.approx(euro["amount_paid"] * 1.2)
    assert usd[dollar["edge_id"]] == dollar["amount_paid"]
    assert usd[yen["edge_id"]] is None


def test_case_events_cannot_be_updated_or_deleted(tmp_path):
    store = CaseStore(tmp_path / "cases.sqlite")
    store.append(1, "k1", analyst="a", action="note", status=None, label=None, note="first")
    with sqlite3.connect(store.path) as connection:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute("UPDATE case_events SET note = 'changed'")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute("DELETE FROM case_events")
    assert [e["note"] for e in store.case(1, "k1")["events"]] == ["first"]


def test_concurrent_appends_are_all_kept_with_distinct_ids(tmp_path):
    store = CaseStore(tmp_path / "cases.sqlite")
    failures = []

    def worker(name):
        try:
            for n in range(10):
                store.append(7, "k7", analyst=name, action="note", status=None, label=None, note=str(n))
        except Exception as exc:
            failures.append(exc)

    threads = [Thread(target=worker, args=(f"analyst{i}",)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    events = store.case(7, "k7")["events"]
    assert not failures
    assert len(events) == 80 and len({e["id"] for e in events}) == 80
    for i in range(8):
        assert [e["note"] for e in events if e["analyst"] == f"analyst{i}"] == [str(n) for n in range(10)]


def test_ring_key_is_the_sorted_edge_hash():
    assert ring_key([3, 1, 2]) == ring_key([1, 2, 3])
    assert ring_key([1, 2, 3]) != ring_key([1, 2])
    assert re.fullmatch(r"[0-9a-f]{16}", ring_key([1, 2, 3]))


def test_case_history_stays_with_the_ring_edges_when_ring_ids_are_renumbered(tmp_path, monkeypatch):
    rebuilt = tmp_path / "rebuilt"
    shutil.copytree(FIXTURES, rebuilt)
    edges = pq.read_table(rebuilt / "early_ring_edges.parquet")
    swapped = [1 if ring == 0 else 0 if ring == 1 else ring for ring in edges["ring_id"].to_pylist()]
    pq.write_table(edges.set_column(0, "ring_id", pa.array(swapped, type=pa.int32())),
                   rebuilt / "early_ring_edges.parquet")
    event = {"analyst": "a", "action": "status", "status": "escalated"}
    monkeypatch.setenv("MULENET_ARTIFACTS", str(FIXTURES))
    with TestClient(app) as before:
        assert before.post("/api/cases/0/events", json=event).status_code == 201
    monkeypatch.setenv("MULENET_ARTIFACTS", str(rebuilt))
    with TestClient(app) as after:
        assert after.get("/api/cases/0").json()["events"] == []
        assert [e["status"] for e in after.get("/api/cases/1").json()["events"]] == ["escalated"]
        listed = {r["ring_id"]: r["status"] for r in after.get("/api/early/rings").json()["items"]}
    assert listed[0] == "new" and listed[1] == "escalated"


def old_case_database(path):
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE case_events (id INTEGER PRIMARY KEY, ring_id INTEGER NOT NULL)")
    return path


def test_a_case_database_without_ring_key_is_refused(tmp_path):
    with pytest.raises(CaseStoreError, match="ring_key"):
        CaseStore(old_case_database(tmp_path / "old.sqlite"))


@pytest.mark.parametrize("action,extra", [
    ("status", {"label": "confirmed"}), ("status", {"note": "x"}),
    ("feedback", {"status": "escalated"}), ("feedback", {"note": "x"}),
    ("note", {"status": "escalated"}), ("note", {"label": "confirmed"}),
    ("assign", {"status": "escalated"}), ("assign", {"label": "confirmed"}),
])
def test_an_event_may_carry_only_the_field_of_its_action(client, action, extra):
    own = {"status": {"status": "investigating"}, "feedback": {"label": "false_positive"},
           "note": {"note": "n"}, "assign": {"note": "n"}}[action]
    response = client.post("/api/cases/0/events", json={"analyst": "a", "action": action, **own, **extra})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_request"
    assert client.get("/api/cases/0").json()["events"] == []


@pytest.mark.parametrize("field", ["analyst", "note"])
def test_control_characters_are_a_400_not_a_500(client, field):
    body = {"analyst": "a", "action": "note", "note": "x", field: "\u0000x"}
    response = client.post("/api/cases/0/events", json=body)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_request"
    assert client.get("/api/cases/0").json()["events"] == []


def test_a_note_may_keep_newlines_and_tabs(client):
    response = client.post("/api/cases/0/events", json={"analyst": "a", "action": "note", "note": "a\nb\tc"})
    assert response.status_code == 201
    assert response.json()["events"][0]["note"] == "a\nb\tc"


@pytest.mark.parametrize("field", ["analyst", "note"])
def test_blank_after_stripping_is_a_400(client, field):
    body = {"analyst": "a", "action": "note", "note": "x", field: "   "}
    assert client.post("/api/cases/0/events", json=body).status_code == 400
    assert client.get("/api/cases/0").json()["events"] == []


def test_analyst_and_note_are_stored_stripped(client):
    body = {"analyst": "  mira ", "action": "note", "note": "\n checked \t"}
    event = client.post("/api/cases/0/events", json=body).json()["events"][0]
    assert (event["analyst"], event["note"]) == ("mira", "checked")


def test_a_host_header_outside_the_allow_list_is_a_400(client):
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/health", headers={"Host": "attacker.example"}).status_code == 400


def ping_client(base_url):
    service = create_service()
    service.add_api_route("/ping", lambda: "pong")
    return TestClient(service, base_url=base_url)


def test_allowed_hosts_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("MULENET_ALLOWED_HOSTS", "mulenet.test, other.test")
    client = ping_client("http://mulenet.test:8000")
    assert client.get("/ping").status_code == 200
    assert client.get("/ping", headers={"Host": "other.test"}).status_code == 200
    assert client.get("/ping", headers={"Host": "127.0.0.1"}).status_code == 400


def test_allowed_hosts_default_to_loopback(monkeypatch):
    monkeypatch.delenv("MULENET_ALLOWED_HOSTS")
    client = ping_client("http://127.0.0.1:8000")
    assert client.get("/ping").status_code == 200
    assert client.get("/ping", headers={"Host": "localhost:8000"}).status_code == 200
    assert client.get("/ping", headers={"Host": "testserver"}).status_code == 400


def test_a_post_body_over_16_kib_is_a_413_before_parsing(client):
    response = client.post("/api/cases/0/events", content=b"x" * 20 * 1024,
                           headers={"Content-Type": "application/json"})
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


def test_a_post_body_of_exactly_16_kib_reaches_validation(client):
    response = client.post("/api/cases/0/events", content=b"x" * 16 * 1024,
                           headers={"Content-Type": "application/json"})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_request"


def test_a_post_without_content_length_is_a_411(client):
    response = client.post("/api/cases/0/events", content=iter([b"{}"]),
                           headers={"Content-Type": "application/json"})
    assert response.status_code == 411
    assert response.json()["error"]["code"] == "length_required"


@pytest.mark.parametrize("length", ["abc", "-1", "1e3"])
def test_a_malformed_content_length_is_a_400(client, length):
    response = client.post("/api/cases/0/events", content=b"{}",
                           headers={"Content-Type": "application/json", "Content-Length": length})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_request"


def check_only_the_case_routes_are_unavailable(client):
    event = {"analyst": "a", "action": "note", "note": "x"}
    for response in (
        client.get("/api/cases/0"), client.post("/api/cases/0/events", json=event),
        client.get("/api/early/rings"), client.get("/api/early/rings/0"),
    ):
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "cases_unavailable"
    for path in ("/api/health", "/api/rings/0", "/api/early/summary", "/api/early/patterns", "/api/early/timeline"):
        assert client.get(path).status_code == 200


def test_a_case_store_that_cannot_be_created_leaves_the_other_routes_serving(tmp_path, monkeypatch):
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory")
    monkeypatch.setenv("MULENET_CASES", str(blocker / "cases.sqlite"))
    monkeypatch.setenv("MULENET_ARTIFACTS", str(FIXTURES))
    with TestClient(app, raise_server_exceptions=False) as client:
        check_only_the_case_routes_are_unavailable(client)


def test_a_case_database_without_ring_key_leaves_the_other_routes_serving(tmp_path, monkeypatch):
    monkeypatch.setenv("MULENET_CASES", str(old_case_database(tmp_path / "old.sqlite")))
    monkeypatch.setenv("MULENET_ARTIFACTS", str(FIXTURES))
    with TestClient(app, raise_server_exceptions=False) as client:
        check_only_the_case_routes_are_unavailable(client)


def test_a_matched_pattern_without_overlap_is_narrated_and_valid():
    ring = {"ring_id": 3, "n_accounts": 2, "n_edges": 1, "first_alert_ts": 1662681781,
            "last_ts": 1662685381, "usd": 10.0}
    matched = {"id": 4, "type": "FAN-IN", "overlap": None}
    text = draft_narrative(ring=ring, accounts=[], reasons=[], matched_pattern=matched, unrated_transfers=0)
    assert "The group overlaps known FAN-IN pattern 4.\n" in text
    assert MatchedPattern.model_validate(matched).overlap is None


def test_narrative_lists_at_most_ten_accounts_and_says_when_nothing_matches():
    accounts = [{"acct_key": f"000:{i:03}", "sent": 12 - i, "received": 0} for i in range(12)]
    ring = {"ring_id": 3, "n_accounts": 12, "n_edges": 1, "first_alert_ts": 1662681781,
            "last_ts": 1662685381, "usd": 1250.5}
    text = draft_narrative(ring=ring, accounts=accounts, reasons=[], matched_pattern=None, unrated_transfers=2)
    assert "000:009" in text and "000:010" not in text
    assert "1 alerted transfer between 12 accounts" in text
    assert "2022-09-09 00:03 UTC" in text and "2022-09-09 01:03 UTC" in text
    assert "1,250.50 USD-equivalent" in text and "no USD rate are not counted (2)" in text
    assert "does not match a known laundering pattern" in text
    assert text.endswith("An analyst must review it before filing.")
