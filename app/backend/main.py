"""FastAPI entry point for the MuleNet analyst dashboard."""

from collections import Counter, defaultdict
from contextlib import asynccontextmanager
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import os
import sqlite3
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ml.early.contract import (
    CADENCES, CASE_STATUSES, CRITERIA, EARLY_SCORERS, SUBSETS, has_early, validate_early,
)
from ml.early.rings import MIN_ACCOUNTS
from ml.post.contract import validate_artifacts

from .cases import CaseStore, CaseStoreError, ring_key
from .models import (
    Account, AccountDetail, Case, CaseEventIn, Earliness, EarlyRing, EarlyRingDetail, EarlyTimeline,
    ErrorResponse, Health, Metrics, OverviewPatterns, OverviewSeries, Page, ProbabilityBin, Ring,
    RingDetail, ScoredTransaction, SearchMatch, TransactionDetail, TruncatedRingDetail,
)
from .narrative import draft_narrative
from .store import InvalidCursor, Store

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACTS = ROOT / "artifacts" / "fixtures"
DEFAULT_CASES = ROOT / ".mulenet" / "cases.sqlite"
NODE_CAP = 300
MAX_BODY_BYTES = 16 * 1024
INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1
logger = logging.getLogger(__name__)
ModelName = Literal["multi_pna_eu", "mega_pna", "mega_pna_ens", "gbt_baseline"]
Limit = Annotated[int, Query(ge=1, le=500)]
Cursor = Annotated[str | None, Query(max_length=4096)]
EarlyScorer = Literal[*EARLY_SCORERS]
Cadence = Literal[*CADENCES]
Criterion = Literal[*CRITERIA]
Subset = Literal[*SUBSETS]
CaseStatusName = Literal[*CASE_STATUSES]
Timestamp = Annotated[int | None, Query(ge=INT64_MIN, le=INT64_MAX)]


@dataclass
class Early:
    summary: dict
    labels: dict[str, str]
    ring_keys: dict[int, str]
    cases: CaseStore | None


class EarlyUnavailable(Exception):
    pass


class CasesUnavailable(Exception):
    pass


def load_early(directory: Path, store: Store) -> Early:
    summary = json.loads((directory / "early.json").read_text(encoding="utf-8"))
    labels = {row["feature"]: row["label"] for row in summary["features"]}
    edges = defaultdict(list)
    for row in store.rows("SELECT ring_id, edge_id FROM early_ring_edges"):
        edges[row["ring_id"]].append(row["edge_id"])
    ring_keys = {ring_id: ring_key(edge_ids) for ring_id, edge_ids in edges.items()}
    try:
        cases = CaseStore(Path(os.environ.get("MULENET_CASES", DEFAULT_CASES)))
    except (OSError, sqlite3.Error, CaseStoreError):
        logger.exception("The case store could not be opened; case routes will answer 503")
        cases = None
    return Early(summary, labels, ring_keys, cases)


def load_metrics(directory: Path, store: Store) -> Metrics:
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    counts = store.rows("""
        SELECT model, count(*) FILTER (WHERE flagged) AS flagged,
               count(*) FILTER (WHERE flagged_b01) AS flagged_b01
        FROM scores GROUP BY model
    """)
    metrics["flags_by_model"] = {row["model"]: row for row in counts}
    for model in metrics["models"]:
        metrics["flags_by_model"].setdefault(model, {"flagged": 0, "flagged_b01": 0})
    metrics["n_detected_rings"] = store.rows("SELECT count(*) AS total FROM rings")[0]["total"]
    formats = store.rows("SELECT DISTINCT pay_format FROM transactions ORDER BY pay_format")
    metrics["pay_formats"] = [row["pay_format"] for row in formats]
    metrics.update(store.rows("""
        SELECT min(ts) AS test_start_ts, max(ts) AS test_end_ts FROM transactions WHERE split = 'test'
    """)[0])
    return Metrics.model_validate(metrics)


@asynccontextmanager
async def lifespan(app: FastAPI):
    artifact_dir = Path(os.environ.get("MULENET_ARTIFACTS", DEFAULT_ARTIFACTS)).resolve()
    errors = validate_artifacts(artifact_dir)
    if errors:
        raise RuntimeError("Artifact validation failed:\n" + "\n".join(errors))
    if has_early(artifact_dir):
        early_errors = validate_early(artifact_dir)
        if early_errors:
            raise RuntimeError("Early-warning artifact validation failed:\n" + "\n".join(early_errors))
    with Store.open(artifact_dir) as store:
        app.state.store = store
        app.state.metrics = load_metrics(artifact_dir, store)
        app.state.early = load_early(artifact_dir, store) if store.early else None
        yield


def error_response(status: int, code: str, message: str, headers=None) -> JSONResponse:
    return JSONResponse(
        {"error": {"code": code, "message": message}}, status_code=status, headers=headers,
    )


def create_service() -> FastAPI:
    service = FastAPI(
        title="MuleNet",
        lifespan=lifespan,
        responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse},
                   500: {"model": ErrorResponse}},
    )
    @service.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, exc: RequestValidationError):
        message = "; ".join(
            f"{'.'.join(map(str, issue['loc'][1:]))}: {issue['msg']}"
            for issue in exc.errors()
        )
        return error_response(400, "bad_request", message)

    @service.exception_handler(InvalidCursor)
    async def cursor_error(_request: Request, exc: InvalidCursor):
        return error_response(400, "bad_request", str(exc))

    @service.exception_handler(EarlyUnavailable)
    async def early_unavailable(_request: Request, _exc: EarlyUnavailable):
        return error_response(404, "early_unavailable",
                              "The early-warning artifacts are not available in this deployment.")

    @service.exception_handler(CasesUnavailable)
    async def cases_unavailable(_request: Request, _exc: CasesUnavailable):
        return error_response(503, "cases_unavailable",
                              "The case store could not be opened, so cases are unavailable.")

    @service.exception_handler(StarletteHTTPException)
    async def http_error(_request: Request, exc: StarletteHTTPException):
        codes = {400: "bad_request", 404: "not_found", 405: "method_not_allowed"}
        if exc.status_code >= 500:
            return error_response(500, "internal_error", "The request could not be completed.")
        return error_response(exc.status_code, codes.get(exc.status_code, "http_error"),
                              str(exc.detail), exc.headers)

    @service.middleware("http")
    async def internal_errors(request: Request, call_next):
        try:
            return await call_next(request)
        except Exception:
            logger.exception("MuleNet API request failed")
            return error_response(500, "internal_error", "The request could not be completed.")

    @service.middleware("http")
    async def cap_post_bodies(request: Request, call_next):
        if request.method == "POST":
            length = request.headers.get("content-length")
            if length is None:
                return error_response(411, "length_required", "A POST request must send a Content-Length header.")
            if not length.isdecimal():
                return error_response(400, "bad_request", "Content-Length must be a whole number of bytes.")
            if int(length) > MAX_BODY_BYTES:
                return error_response(413, "payload_too_large",
                                      f"The request body must not exceed {MAX_BODY_BYTES} bytes.")
        return await call_next(request)

    service.add_middleware(
        CORSMiddleware,
        allow_origins=[os.environ.get("MULENET_FRONTEND_ORIGIN", "http://localhost:3000")],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    hosts = os.environ.get("MULENET_ALLOWED_HOSTS", "127.0.0.1,localhost").split(",")
    service.add_middleware(TrustedHostMiddleware, allowed_hosts=[host.strip() for host in hosts])
    return service


def get_store(request: Request) -> Store:
    return request.app.state.store


def get_metrics(request: Request) -> Metrics:
    return request.app.state.metrics


def get_early(request: Request) -> Early:
    early = request.app.state.early
    if early is None:
        raise EarlyUnavailable
    return early


def get_cases(early: Annotated[Early, Depends(get_early)]) -> CaseStore:
    if early.cases is None:
        raise CasesUnavailable
    return early.cases


Db = Annotated[Store, Depends(get_store)]
ArtifactMetrics = Annotated[Metrics, Depends(get_metrics)]
EarlyArtifacts = Annotated[Early, Depends(get_early)]
Cases = Annotated[CaseStore, Depends(get_cases)]
app = create_service()
early_routes = APIRouter(dependencies=[Depends(get_early)])


def find(store: Store, table: str, key: str, value: int | str) -> dict:
    rows = store.rows(f"SELECT * FROM {table} WHERE {key} = ?", [value])
    if not rows:
        raise HTTPException(404, f"No record found for {key} {value}.")
    return rows[0]


@app.get("/api/health")
def health(store: Db) -> Health:
    store.rows("SELECT 1")
    return Health(status="ok")


@app.get("/api/metrics")
def metrics(data: ArtifactMetrics) -> Metrics:
    return data


@app.get("/api/overview/series", response_model=OverviewSeries)
def overview_series(store: Db, data: ArtifactMetrics, model: ModelName | None = None,
                    bucket: Literal["hour"] = "hour"):
    rows = store.rows("""
        SELECT epoch(time_bucket(INTERVAL '1 hour', to_timestamp(t.ts)))::BIGINT AS ts,
               min(t.ts) AS first_ts, max(t.ts) AS last_ts,
               count(*) FILTER (WHERE s.flagged) AS flagged,
               count(*) FILTER (WHERE t.is_laundering = 1) AS laundering,
               sum(t.amount_paid) FILTER (WHERE s.flagged AND t.pay_cur = 'US Dollar') AS usd
        FROM transactions t LEFT JOIN scores s ON t.edge_id = s.edge_id AND s.model = ?
        WHERE t.split = 'test'
        GROUP BY 1 ORDER BY 1
    """, [model or data.default_model])
    if not rows:
        return {"start_ts": None, "end_ts": None, "flagged_amount_usd": 0, "items": []}
    by_hour = {row["ts"]: row for row in rows}
    return {
        "start_ts": rows[0]["first_ts"],
        "end_ts": rows[-1]["last_ts"],
        "flagged_amount_usd": sum(row["usd"] or 0 for row in rows),
        "items": [
            by_hour.get(ts, {"ts": ts, "flagged": 0, "laundering": 0})
            for ts in range(rows[0]["ts"], rows[-1]["ts"] + 3600, 3600)
        ],
    }


FLAGGED_TEST = """
    FROM transactions t JOIN scores s USING (edge_id)
    WHERE t.split = 'test' AND s.model = ? AND s.flagged
"""


@app.get("/api/overview/histogram", response_model=list[ProbabilityBin])
def overview_histogram(store: Db, data: ArtifactMetrics, model: ModelName | None = None,
                       bins: Annotated[int, Query(ge=1, le=100)] = 8):
    return store.rows(f"""
        WITH flagged AS (SELECT s.prob {FLAGGED_TEST}),
        domain AS (SELECT CASE WHEN min(prob) >= 0.5 THEN 0.5 ELSE 0.0 END AS low FROM flagged),
        counts AS (
            SELECT least(? - 1, floor((prob - low) / (1.0 - low) * ?)::INTEGER) AS bin,
                   count(*) AS count
            FROM flagged CROSS JOIN domain GROUP BY 1
        )
        SELECT low + (1.0 - low) * bin / ? AS start,
               low + (1.0 - low) * (bin + 1) / ? AS "end",
               coalesce(counts.count, 0) AS count
        FROM domain CROSS JOIN range(?) AS bins(bin) LEFT JOIN counts USING (bin)
        ORDER BY bin
    """, [model or data.default_model, bins, bins, bins, bins, bins])


@app.get("/api/overview/patterns", response_model=OverviewPatterns)
def overview_patterns(store: Db, data: ArtifactMetrics, model: ModelName | None = None):
    # V2 supplies one set of account and ring artifacts, built with the default model.
    items = store.rows("""
        SELECT matched_type, count(*) AS count, sum(total_amount_usd) AS total_amount_usd
        FROM rings GROUP BY matched_type ORDER BY count DESC, matched_type NULLS LAST
    """)
    amounts = [row["total_amount_usd"] for row in items if row["total_amount_usd"] is not None]
    return {
        "model": data.default_model,
        "ring_count": sum(row["count"] for row in items),
        "alerted_accounts": store.rows("SELECT count(*) AS total FROM accounts WHERE alerted_1pct")[0]["total"],
        "total_amount_usd": sum(amounts) if amounts else None,
        "items": items,
    }


@app.get("/api/activity", response_model=list[ScoredTransaction])
def activity(store: Db, data: ArtifactMetrics, model: ModelName | None = None, limit: Limit = 50):
    return store.rows(f"""
        SELECT t.*, s.model, s.prob, s.flagged, s.flagged_b01
        {FLAGGED_TEST} ORDER BY t.ts DESC, t.edge_id LIMIT ?
    """, [model or data.default_model, limit])


@app.get("/api/search", response_model=list[SearchMatch])
def search(store: Db, q: Annotated[str, Query(min_length=1, max_length=128)]):
    term = q.strip()
    if not term:
        return []
    return store.rows("""
        SELECT kind, id FROM (
            SELECT 0 AS priority, 'transaction' AS kind, edge_id::VARCHAR AS id
            FROM transactions WHERE edge_id = try_cast(? AS BIGINT) AND edge_id::VARCHAR = ?
            UNION ALL
            SELECT 1 AS priority, 'account' AS kind, acct_key AS id
            FROM accounts WHERE starts_with(lower(acct_key), lower(?))
        ) ORDER BY priority, id LIMIT 8
    """, [term, term, term])


@app.get("/api/transactions", response_model=Page[ScoredTransaction])
def transactions(
    store: Db,
    data: ArtifactMetrics,
    model: ModelName | None = None,
    min_prob: Annotated[float | None, Query(ge=0, le=1)] = None,
    label: Annotated[int | None, Query(ge=0, le=1)] = None,
    pay_format: Annotated[str | None, Query(min_length=1, max_length=128)] = None,
    from_ts: Timestamp = None,
    to_ts: Timestamp = None,
    flagged: Literal["threshold", "b01"] | None = None,
    sort: Literal["prob", "ts"] = "prob",
    limit: Limit = 50,
    cursor: Cursor = None,
):
    if from_ts is not None and to_ts is not None and from_ts > to_ts:
        raise HTTPException(400, "from_ts must be less than or equal to to_ts.")
    conditions = ["s.model = ?"]
    params = [model or data.default_model]
    for clause, value in (
        ("s.prob >= ?", min_prob),
        ("t.is_laundering = ?", label),
        ("t.pay_format = ?", pay_format),
        ("t.ts >= ?", from_ts),
        ("t.ts <= ?", to_ts),
    ):
        if value is not None:
            conditions.append(clause)
            params.append(value)
    if flagged is not None:
        conditions.append("s.flagged" if flagged == "threshold" else "s.flagged_b01")
    query = """
        SELECT t.*, s.model, s.prob, s.flagged, s.flagged_b01
        FROM transactions t JOIN scores s USING (edge_id)
        WHERE
    """ + " AND ".join(conditions)
    return store.page(query, params, sort=sort, key="edge_id", limit=limit, cursor=cursor,
                      rank_type=float if sort == "prob" else int)


@app.get("/api/transactions/{edge_id}", response_model=TransactionDetail)
def transaction(edge_id: int, store: Db):
    if not INT64_MIN <= edge_id <= INT64_MAX:
        raise HTTPException(400, "edge_id is outside the signed 64-bit range.")
    row = find(store, "transactions", "edge_id", edge_id)
    row["scores"] = store.rows("SELECT * EXCLUDE (edge_id) FROM scores WHERE edge_id = ? ORDER BY model",
                              [edge_id])
    return row


@app.get("/api/accounts", response_model=Page[Account])
def accounts(
    store: Db,
    sort: Literal["risk_max", "n_flagged"] = "risk_max",
    alerted: Literal["true", "false"] | None = None,
    limit: Limit = 50,
    cursor: Cursor = None,
):
    query = "SELECT * FROM accounts"
    params = []
    if alerted is not None:
        query += " WHERE alerted_1pct = ?"
        params.append(alerted == "true")
    return store.page(query, params, sort=sort, key="acct_key", limit=limit, cursor=cursor,
                      rank_type=float if sort == "risk_max" else int, key_type=str)


@app.get("/api/accounts/{acct_key}", response_model=AccountDetail)
def account(acct_key: str, store: Db):
    row = find(store, "accounts", "acct_key", acct_key)
    edges = store.rows("""
        WITH incident AS (
            SELECT * FROM transactions
            WHERE from_bank || ':' || from_acct = ? OR to_bank || ':' || to_acct = ?
        ), edge_scores AS (
            SELECT s.edge_id, list(struct_pack(
                model := s.model, prob := s.prob, flagged := s.flagged, flagged_b01 := s.flagged_b01
            ) ORDER BY s.model) AS scores
            FROM scores s JOIN incident USING (edge_id) GROUP BY s.edge_id
        )
        SELECT incident.*, coalesce(edge_scores.scores, []) AS scores
        FROM incident LEFT JOIN edge_scores USING (edge_id) ORDER BY ts DESC, edge_id
    """, [acct_key, acct_key])
    ring = find(store, "rings", "ring_id", row["ring_id"]) if row["ring_id"] is not None else None
    return {"account": row, "edges": edges, "ring": ring}


@app.get("/api/rings", response_model=Page[Ring])
def rings(
    store: Db,
    sort: Literal["max_risk", "n_accounts"] = "max_risk",
    matched: Literal["true", "false"] | None = None,
    limit: Limit = 50,
    cursor: Cursor = None,
):
    query = "SELECT * FROM rings"
    if matched == "true":
        query += " WHERE matched_pattern_id IS NOT NULL"
    elif matched == "false":
        query += " WHERE matched_pattern_id IS NULL"
    return store.page(query, [], sort=sort, key="ring_id", limit=limit, cursor=cursor,
                      rank_type=float if sort == "max_risk" else int)


RING_TRANSFERS = """
    SELECT t.edge_id AS id, from_bank || ':' || from_acct AS source,
           to_bank || ':' || to_acct AS target, t.amount_paid AS amount,
           t.ts, t.is_laundering
    FROM transactions t JOIN ring_edges re USING (edge_id) WHERE re.ring_id = ?
"""


@app.get("/api/rings/{ring_id}", response_model=TruncatedRingDetail | RingDetail)
def ring_detail(ring_id: int, store: Db, data: ArtifactMetrics):
    if not -(2**31) <= ring_id < 2**31:
        raise HTTPException(400, "ring_id is outside the signed 32-bit range.")
    ring = find(store, "rings", "ring_id", ring_id)
    nodes = store.rows(f"""
        WITH transfers AS ({RING_TRANSFERS}), members AS (
            SELECT source AS id FROM transfers
            UNION SELECT target FROM transfers
            UNION SELECT acct_key FROM accounts WHERE ring_id = ?
        )
        SELECT members.id, coalesce(a.risk_max, 0) AS risk,
               coalesce(a.label_touch, 0) AS label_touch, split_part(members.id, ':', 1) AS bank,
               count(*) OVER () AS total
        FROM members LEFT JOIN accounts a ON a.acct_key = members.id
        ORDER BY risk DESC, members.id LIMIT ?
    """, [ring_id, ring_id, NODE_CAP])
    total = nodes[0]["total"] if nodes else 0
    node_ids = [node["id"] for node in nodes]
    edges = store.rows(f"""
        SELECT transfers.*, s.prob
        FROM ({RING_TRANSFERS}) transfers
        LEFT JOIN scores s ON transfers.id = s.edge_id AND s.model = ?
        WHERE source IN (SELECT unnest(?::VARCHAR[]))
          AND target IN (SELECT unnest(?::VARCHAR[]))
        ORDER BY ts, id
    """, [ring_id, data.default_model, node_ids, node_ids])
    result = {"ring": ring, "nodes": nodes, "edges": edges}
    if total > NODE_CAP:
        result.update(truncated=True, n_nodes_total=total)
    return result


EARLY_RING_COLUMNS = """
    r.ring_id, r.n_accounts, r.n_edges, r.first_alert_ts, r.last_ts, r.usd_total AS usd, r.max_prob,
    r.matched_pattern_id, r.matched_type, r.overlap
"""
EARLY_RING_SORTS = {
    "first_alert": ("first_alert_ts", int), "usd": ("usd", float),
    "size": ("n_accounts", int), "risk": ("max_prob", float),
}
RING_EDGES = """
    SELECT re.ring_id, t.edge_id, t.ts, t.from_bank || ':' || t.from_acct AS src,
           t.to_bank || ':' || t.to_acct AS dst, s.prob, s.flagged, s.flagged_ctx, u.usd
    FROM early_ring_edges re
    JOIN transactions t USING (edge_id) JOIN early_scores s USING (edge_id)
    LEFT JOIN edge_usd u USING (edge_id)
"""


def find_early_ring(store: Store, ring_id: int) -> dict:
    if not -(2**31) <= ring_id < 2**31:
        raise HTTPException(400, "ring_id is outside the signed 32-bit range.")
    rows = store.rows(f"SELECT {EARLY_RING_COLUMNS} FROM early_rings r WHERE r.ring_id = ?", [ring_id])
    if not rows:
        raise HTTPException(404, f"No record found for ring_id {ring_id}.")
    return rows[0]


def timeline_rings(edges: list[dict]) -> list[dict]:
    """Groups of alerted transfers connected so far that span at least MIN_ACCOUNTS accounts.

    `edges` must be ordered by (ts, edge_id). A group is formed at the transfer that first gives it
    MIN_ACCOUNTS accounts; when groups merge, the merged group is formed at the earliest time of the
    parts that had formed. Rows are newest-formed first, then by ring id and first alert.
    """
    parent: dict[str, str] = {}
    size: dict[str, int] = {}
    formed: dict[str, int | None] = {}

    def find(account: str) -> str:
        if account not in parent:
            parent[account], size[account], formed[account] = account, 1, None
        while parent[account] != account:
            parent[account] = parent[parent[account]]
            account = parent[account]
        return account

    for edge in edges:
        a, b = find(edge["src"]), find(edge["dst"])
        if a != b:
            parent[b] = a
            size[a] += size[b]
            times = [time for time in (formed[a], formed[b]) if time is not None]
            formed[a] = min(times) if times else None
        if formed[a] is None and size[a] >= MIN_ACCOUNTS:
            formed[a] = edge["ts"]
    groups: dict[str, dict] = {}
    for edge in edges:
        root = find(edge["src"])
        if size[root] < MIN_ACCOUNTS:
            continue
        group = groups.setdefault(root, {
            "ring_id": edge["ring_id"], "n_accounts": size[root], "n_edges": 0, "first_alert_ts": edge["ts"],
            "formed_ts": formed[root], "usd": 0.0, "max_prob": edge["prob"],
        })
        group["n_edges"] += 1
        group["last_ts"] = edge["ts"]
        group["usd"] += edge["usd"] or 0.0
        group["max_prob"] = max(group["max_prob"], edge["prob"])
    return sorted(groups.values(), key=lambda g: (-g["formed_ts"], g["ring_id"], g["first_alert_ts"]))


@early_routes.get("/api/early/summary")
def early_summary(early: EarlyArtifacts) -> dict:
    return early.summary


@early_routes.get("/api/early/patterns", response_model=list[Earliness])
def early_patterns(
    store: Db,
    scorer: EarlyScorer = "early_ctx",
    cadence: Cadence = "hourly",
    criterion: Criterion = "edge",
    subset: Subset = "all",
):
    return store.rows("""
        SELECT * FROM earliness
        WHERE scorer = ? AND cadence = ? AND criterion = ? AND subset = ?
        ORDER BY start_ts, pattern_id
    """, [scorer, cadence, criterion, subset])


@early_routes.get("/api/early/timeline", response_model=EarlyTimeline)
def early_timeline(store: Db, early: EarlyArtifacts, at: Timestamp = None):
    start, end = early.summary["window"]["start_ts"], early.summary["window"]["end_ts"]
    if at is None:
        at = end
    if not start <= at <= end:
        raise HTTPException(400, f"at must lie within the window {start} to {end}.")
    edges = store.rows(f"""
        SELECT ring_id, edge_id, ts, src, dst, prob, usd
        FROM ({RING_EDGES} WHERE s.flagged_ctx AND t.ts <= ?) AS so_far ORDER BY ts, edge_id
    """, [at])
    matched = {row["ring_id"]: row["matched_type"]
               for row in store.rows("SELECT ring_id, matched_type FROM early_rings")}
    rings = [{**ring, "matched_type": matched[ring["ring_id"]]} for ring in timeline_rings(edges)]
    alerts = store.rows("""
        SELECT t.ts // 3600 * 3600 AS hour, count(*) FILTER (WHERE t.ts <= ?) AS so_far, count(*) AS alerts
        FROM early_scores s JOIN transactions t USING (edge_id) WHERE s.flagged_ctx GROUP BY 1
    """, [at])
    per_hour = {row["hour"]: row["alerts"] for row in alerts}
    return {
        "at": at,
        "alerts": sum(row["so_far"] for row in alerts),
        "rings": rings,
        "hourly": [{"ts": hour, "alerts": per_hour.get(hour, 0)}
                   for hour in range(start // 3600 * 3600, end // 3600 * 3600 + 3600, 3600)],
    }


@early_routes.get("/api/early/rings", response_model=Page[EarlyRing])
def early_rings(
    store: Db,
    early: EarlyArtifacts,
    cases: Cases,
    status: CaseStatusName | None = None,
    sort: Literal["first_alert", "usd", "size", "risk"] = "first_alert",
    limit: Limit = 50,
    cursor: Cursor = None,
):
    by_key = cases.statuses()
    statuses = {ring_id: by_key[key] for ring_id, key in early.ring_keys.items() if key in by_key}
    query = f"""
        WITH state AS (SELECT unnest(?::INTEGER[]) AS ring_id, unnest(?::VARCHAR[]) AS status)
        SELECT {EARLY_RING_COLUMNS}, coalesce(state.status, 'new') AS status
        FROM early_rings r LEFT JOIN state USING (ring_id)
    """
    params = [list(statuses), list(statuses.values())]
    if status is not None:
        query += " WHERE coalesce(state.status, 'new') = ?"
        params.append(status)
    column, rank_type = EARLY_RING_SORTS[sort]
    return store.page(query, params, sort=column, key="ring_id", limit=limit, cursor=cursor,
                      rank_type=rank_type, scope_params=[status])


@early_routes.get("/api/early/rings/{ring_id}", response_model=EarlyRingDetail)
def early_ring(ring_id: int, store: Db, early: EarlyArtifacts, cases: Cases):
    ring = find_early_ring(store, ring_id)
    edges = store.rows(f"""
        SELECT edge_id, ts, src AS "from", dst AS "to", usd, prob, flagged, flagged_ctx
        FROM ({RING_EDGES} WHERE re.ring_id = ?) AS ring_edges ORDER BY ts, edge_id
    """, [ring_id])
    sent = Counter(edge["from"] for edge in edges)
    received = Counter(edge["to"] for edge in edges)
    accounts = sorted(
        ({"acct_key": key, "sent": sent[key], "received": received[key]} for key in sent.keys() | received.keys()),
        key=lambda account: (-account["sent"] - account["received"], account["acct_key"]),
    )
    members, usd, growth = set(), 0.0, []
    for edge in edges:
        members.update((edge["from"], edge["to"]))
        usd += edge["usd"] or 0.0
        growth.append({"ts": edge["ts"], "accounts": len(members), "usd": usd})
    reasons = store.rows("""
        SELECT r.feature, avg(r.value) AS mean_value, avg(r.contribution) AS mean_contribution,
               count(*) AS n_edges
        FROM early_reasons r JOIN early_ring_edges re USING (edge_id)
        WHERE re.ring_id = ? GROUP BY r.feature ORDER BY sum(r.contribution) DESC, r.feature LIMIT 5
    """, [ring_id])
    for reason in reasons:
        reason["label"] = early.labels[reason["feature"]]
    watchlist = store.rows("""
        SELECT w.rank, w.acct_key, w.score, w.links, w.in_pattern, a.acct_key IS NOT NULL AS has_profile
        FROM early_watchlist w LEFT JOIN accounts a ON a.acct_key = w.acct_key
        WHERE w.ring_id = ? ORDER BY w.rank
    """, [ring_id])
    matched = None
    if ring["matched_pattern_id"] is not None:
        matched = {"id": ring["matched_pattern_id"], "type": ring["matched_type"], "overlap": ring["overlap"]}
    case = cases.case(ring_id, early.ring_keys[ring_id])
    return {
        "ring": {**ring, "status": case["status"]},
        "accounts": accounts,
        "edges": edges,
        "growth": growth,
        "reasons": reasons,
        "watchlist": watchlist,
        "matched_pattern": matched,
        "narrative": draft_narrative(
            ring=ring, accounts=accounts, reasons=reasons, matched_pattern=matched,
            unrated_transfers=sum(edge["usd"] is None for edge in edges),
        ),
        "case": case,
    }


@early_routes.get("/api/cases/{ring_id}", response_model=Case)
def get_case(ring_id: int, store: Db, early: EarlyArtifacts, cases: Cases):
    find_early_ring(store, ring_id)
    return cases.case(ring_id, early.ring_keys[ring_id])


@early_routes.post("/api/cases/{ring_id}/events", response_model=Case, status_code=201)
def add_case_event(ring_id: int, event: CaseEventIn, store: Db, early: EarlyArtifacts, cases: Cases):
    find_early_ring(store, ring_id)
    return cases.append(ring_id, early.ring_keys[ring_id], **event.model_dump())


app.include_router(early_routes)
