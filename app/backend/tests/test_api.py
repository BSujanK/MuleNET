import json
from pathlib import Path
import shutil

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from app.backend.main import app

FIXTURES = Path(__file__).resolve().parents[3] / "artifacts" / "fixtures"


@pytest.fixture
def client():
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MULENET_ARTIFACTS", str(FIXTURES))
        with TestClient(app, raise_server_exceptions=False) as test_client:
            yield test_client


def test_health(client):
    assert client.get("/api/health").json() == {"status": "ok"}


def test_metrics_preserve_v2_and_supply_artifact_counts(client):
    actual = client.get("/api/metrics").json()
    expected = json.loads((FIXTURES / "metrics.json").read_text())
    assert {key: actual[key] for key in expected} == expected
    assert actual["n_detected_rings"] == pq.ParquetFile(FIXTURES / "rings.parquet").metadata.num_rows
    for model, counts in actual["flags_by_model"].items():
        scores = pq.read_table(FIXTURES / "scores.parquet", filters=[("model", "=", model)])
        assert counts == {flag: sum(scores[flag].to_pylist()) for flag in ("flagged", "flagged_b01")}


def flagged_test_rows(model):
    scores = pq.read_table(FIXTURES / "scores.parquet", filters=[
        ("model", "=", model), ("flagged", "=", True),
    ]).to_pylist()
    probabilities = {row["edge_id"]: row["prob"] for row in scores}
    transfers = pq.read_table(FIXTURES / "transactions.parquet", filters=[("split", "=", "test")]).to_pylist()
    return transfers, [dict(row, prob=probabilities[row["edge_id"]])
                       for row in transfers if row["edge_id"] in probabilities]


def test_overview_series_covers_test_hours_and_sums_only_usd_paid_flags(client):
    transfers, flagged = flagged_test_rows("mega_pna")
    response = client.get("/api/overview/series?model=mega_pna&bucket=hour")
    assert response.status_code == 200
    series = response.json()
    assert series["start_ts"] == min(row["ts"] for row in transfers)
    assert series["end_ts"] == max(row["ts"] for row in transfers)
    assert series["flagged_amount_usd"] == pytest.approx(sum(
        row["amount_paid"] for row in flagged if row["pay_cur"] == "US Dollar"
    ))
    assert [row["ts"] for row in series["items"]] == list(range(
        series["start_ts"] // 3600 * 3600, (series["end_ts"] // 3600 + 1) * 3600, 3600,
    ))
    for bucket in series["items"]:
        start = bucket["ts"]
        assert bucket["flagged"] == sum(start <= row["ts"] < start + 3600 for row in flagged)
        assert bucket["laundering"] == sum(start <= row["ts"] < start + 3600 and row["is_laundering"]
                                           for row in transfers)
    assert client.get("/api/overview/series?bucket=day").status_code == 400


def test_overview_histogram_counts_each_flag_once_in_its_probability_bin(client):
    _, flagged = flagged_test_rows("multi_pna_eu")
    response = client.get("/api/overview/histogram?model=multi_pna_eu&bins=8")
    assert response.status_code == 200
    bins = response.json()
    assert len(bins) == 8 and bins[-1]["end"] == 1
    assert sum(group["count"] for group in bins) == len(flagged)
    for group in bins:
        assert group["count"] == sum(group["start"] <= row["prob"] < group["end"]
                                     or row["prob"] == group["end"] == 1 for row in flagged)
    assert client.get("/api/overview/histogram?bins=0").status_code == 400


def test_overview_patterns_group_the_default_model_artifact(client):
    response = client.get("/api/overview/patterns?model=mega_pna")
    assert response.status_code == 200
    patterns = response.json()
    rings = pq.read_table(FIXTURES / "rings.parquet").to_pylist()
    assert patterns["model"] == client.get("/api/metrics").json()["default_model"]
    assert patterns["ring_count"] == len(rings)
    assert patterns["alerted_accounts"] == sum(pq.read_table(
        FIXTURES / "accounts.parquet", columns=["alerted_1pct"],
    )["alerted_1pct"].to_pylist())
    assert patterns["total_amount_usd"] == pytest.approx(sum(row["total_amount_usd"] or 0 for row in rings))
    for group in patterns["items"]:
        members = [row for row in rings if row["matched_type"] == group["matched_type"]]
        amounts = [row["total_amount_usd"] for row in members if row["total_amount_usd"] is not None]
        assert group["count"] == len(members)
        assert group["total_amount_usd"] == (pytest.approx(sum(amounts)) if amounts else None)
    assert client.get("/api/overview/patterns?model=absent").status_code == 400


def test_activity_returns_latest_flagged_test_transfers_for_requested_model(client):
    _, flagged = flagged_test_rows("multi_pna_eu")
    response = client.get("/api/activity?model=multi_pna_eu&limit=7")
    assert response.status_code == 200
    rows = response.json()
    expected = sorted(flagged, key=lambda row: (-row["ts"], row["edge_id"]))[:7]
    assert [row["edge_id"] for row in rows] == [row["edge_id"] for row in expected]
    assert all(row["split"] == "test" and row["model"] == "multi_pna_eu" and row["flagged"] for row in rows)
    assert client.get("/api/activity?limit=501").status_code == 400


def test_search_returns_account_prefixes_and_exact_transaction_ids(client):
    accounts = pq.read_table(FIXTURES / "accounts.parquet", columns=["acct_key"])["acct_key"].to_pylist()
    prefix = accounts[0].split(":")[0] + ":"
    response = client.get("/api/search", params={"q": prefix})
    assert response.status_code == 200
    assert response.json() == [{"kind": "account", "id": key}
                               for key in sorted(key for key in accounts if key.startswith(prefix))[:8]]
    assert client.get("/api/search?q=2400").json()[0] == {"kind": "transaction", "id": "2400"}
    assert client.get("/api/search?q=02400").json() == []
    assert client.get("/api/search?q=missing%25").json() == []
    assert client.get("/api/search?q=").status_code == 400


@pytest.mark.parametrize("flagged,column", [("threshold", "flagged"), ("b01", "flagged_b01")])
def test_transactions_support_both_flag_budgets(client, flagged, column):
    response = client.get("/api/transactions", params={"model": "mega_pna", "flagged": flagged})
    assert response.status_code == 200
    rows = response.json()["items"]
    assert rows and all(row["model"] == "mega_pna" and row[column] for row in rows)


def test_transaction_filters_combine_with_inclusive_timestamps(client):
    edge = client.get("/api/transactions?flagged=b01").json()["items"][0]
    response = client.get("/api/transactions", params={
        "model": edge["model"], "label": edge["is_laundering"], "pay_format": edge["pay_format"],
        "min_prob": edge["prob"], "from_ts": edge["ts"], "to_ts": edge["ts"], "sort": "ts",
    })
    assert response.status_code == 200
    assert [row["edge_id"] for row in response.json()["items"]] == [edge["edge_id"]]


def test_transaction_detail_returns_every_model_score(client):
    response = client.get("/api/transactions/2400")
    assert response.status_code == 200
    detail = response.json()
    assert detail["edge_id"] == 2400
    assert {score["model"] for score in detail["scores"]} == {"multi_pna_eu", "mega_pna", "mega_pna_ens"}
    assert client.get("/api/transactions/0").json()["scores"] == []


def test_accounts_can_filter_to_top_one_percent(client):
    rows = client.get("/api/accounts?sort=n_flagged&alerted=true").json()["items"]
    assert rows and all(row["alerted_1pct"] for row in rows)
    assert [(-row["n_flagged"], row["acct_key"]) for row in rows] == sorted(
        (-row["n_flagged"], row["acct_key"]) for row in rows
    )


def test_account_detail_returns_incident_edges_and_ring(client):
    account = client.get("/api/accounts?limit=1").json()["items"][0]
    key = account["acct_key"]
    detail = client.get(f"/api/accounts/{key}").json()
    assert detail["account"] == account
    assert detail["ring"]["ring_id"] == account["ring_id"]
    assert any(edge["scores"] for edge in detail["edges"])
    for edge in detail["edges"]:
        assert key in {f"{edge['from_bank']}:{edge['from_acct']}", f"{edge['to_bank']}:{edge['to_acct']}"}
        assert bool(edge["scores"]) == (edge["split"] == "test")


@pytest.mark.parametrize("matched", ["true", "false"])
def test_rings_can_filter_by_match(client, matched):
    response = client.get("/api/rings", params={"sort": "n_accounts", "matched": matched})
    assert response.status_code == 200
    rows = response.json()["items"]
    expected = pq.read_table(FIXTURES / "rings.parquet").to_pylist()
    ids = [row["ring_id"] for row in expected if (row["matched_pattern_id"] is not None) == (matched == "true")]
    assert {row["ring_id"] for row in rows} == set(ids)


def test_ring_detail_links_directed_edges_to_returned_nodes(client):
    response = client.get("/api/rings/0")
    assert response.status_code == 200
    detail = response.json()
    assert set(detail) == {"ring", "nodes", "edges"}
    assert len(detail["nodes"]) == detail["ring"]["n_accounts"]
    assert len(detail["edges"]) == detail["ring"]["n_edges"]
    ids = {node["id"] for node in detail["nodes"]}
    for edge in detail["edges"]:
        assert {edge["source"], edge["target"]} <= ids
        assert 0 <= edge["prob"] <= 1
        transaction = client.get(f"/api/transactions/{edge['id']}").json()
        assert edge["source"] == f"{transaction['from_bank']}:{transaction['from_acct']}"
        assert edge["target"] == f"{transaction['to_bank']}:{transaction['to_acct']}"


def test_ring_node_cap_preserves_renderable_edges(monkeypatch, tmp_path):
    folder = tmp_path / "artifacts"
    shutil.copytree(FIXTURES, folder)
    path = folder / "accounts.parquet"
    accounts = pq.read_table(path)
    extra = [{
        "acct_key": f"test:{index:03}", "ring_id": 0, "risk_max": 0, "risk_mean": 0,
        "n_in": 0, "n_out": 0, "n_flagged": 0, "label_touch": 0, "label_sender": 0,
        "in_pattern": 0, "alerted_1pct": False,
    } for index in range(301)]
    pq.write_table(pa.concat_tables([accounts, pa.Table.from_pylist(extra, schema=accounts.schema)]), path)
    monkeypatch.setenv("MULENET_ARTIFACTS", str(folder))
    with TestClient(app) as client:
        detail = client.get("/api/rings/0").json()
    assert detail["truncated"] is True
    assert detail["n_nodes_total"] == detail["ring"]["n_accounts"] + len(extra)
    assert len(detail["nodes"]) == 300
    ids = {node["id"] for node in detail["nodes"]}
    assert detail["edges"] and all({edge["source"], edge["target"]} <= ids for edge in detail["edges"])


@pytest.mark.parametrize("path,sort,key", [
    ("transactions", "prob", "edge_id"),
    ("transactions", "ts", "edge_id"),
    ("accounts", "n_flagged", "acct_key"),
    ("rings", "n_accounts", "ring_id"),
])
def test_pagination_through_ties_has_no_gaps_or_duplicates(client, path, sort, key):
    def collect(limit):
        rows = []
        cursor = None
        while True:
            params = {"sort": sort, "limit": limit}
            if cursor is not None:
                params["cursor"] = cursor
            response = client.get(f"/api/{path}", params=params)
            assert response.status_code == 200
            page = response.json()
            rows.extend(page["items"])
            cursor = page["next_cursor"]
            if cursor is None:
                return rows
            assert len(page["items"]) == limit
            assert len(rows) < 1000

    rows = collect(17)
    assert rows == collect(500)
    assert len({row[key] for row in rows}) == len(rows)
    assert [(-row[sort], row[key]) for row in rows] == sorted((-row[sort], row[key]) for row in rows)


@pytest.mark.parametrize("path", [
    "transactions?limit=501", "transactions?model=absent", "transactions?from_ts=9&to_ts=8",
    "transactions?min_prob=nan", "transactions?flagged=yes", "transactions?label=2",
    "transactions?cursor=broken", "transactions/no-id", "accounts?sort=unknown",
    "accounts?alerted=maybe", "rings?matched=maybe",
])
def test_bad_parameters_use_400_error_envelope(client, path):
    response = client.get(f"/api/{path}")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_request"


def test_cursor_cannot_be_reused_with_other_filters(client):
    cursor = client.get("/api/transactions?limit=2").json()["next_cursor"]
    response = client.get("/api/transactions", params={"cursor": cursor, "label": 1})
    assert response.status_code == 400


@pytest.mark.parametrize("path", ["transactions/90000", "accounts/999%3Aabsent", "rings/90000"])
def test_unknown_ids_use_404_error_envelope(client, path):
    response = client.get(f"/api/{path}")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_internal_errors_hide_exception_details(client, monkeypatch):
    def unavailable(*_args):
        raise RuntimeError("Internal detail")

    monkeypatch.setattr(app.state.store, "rows", unavailable)
    response = client.get("/api/health")
    assert response.status_code == 500
    assert response.json() == {
        "error": {"code": "internal_error", "message": "The request could not be completed."},
    }


def test_api_is_read_only_and_leaves_artifacts_untouched(client):
    def snapshot():
        return {path.name: (path.stat().st_mtime_ns, path.read_bytes()) for path in FIXTURES.iterdir()}

    before = snapshot()
    for send in (client.post, client.put, client.delete):
        response = send("/api/transactions")
        assert response.status_code == 405
        assert response.json() == {"error": {"code": "method_not_allowed", "message": "Method Not Allowed"}}
    assert snapshot() == before


def test_only_configured_frontend_origin_is_allowed(client):
    for origin in ("http://localhost:3000", "http://localhost:9999"):
        response = client.get("/api/health", headers={"Origin": origin})
        assert response.headers.get("access-control-allow-origin") == (
            origin if origin.endswith(":3000") else None
        )


def test_startup_reports_each_missing_artifact(monkeypatch, tmp_path):
    monkeypatch.setenv("MULENET_ARTIFACTS", str(tmp_path))
    with pytest.raises(RuntimeError, match="Artifact validation failed") as error:
        with TestClient(app):
            pytest.fail("An invalid artifact directory must block startup.")
    assert "transactions.parquet: file is missing" in str(error.value)
    assert "metrics.json: file is missing" in str(error.value)
