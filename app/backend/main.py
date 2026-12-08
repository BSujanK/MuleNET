"""FastAPI entry point for the MuleNet analyst dashboard."""

from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
import os
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from ml.post.contract import validate_artifacts

from .models import (
    Account, AccountDetail, ErrorResponse, Health, Metrics, Page, Ring, RingDetail,
    ScoredTransaction, TransactionDetail, TruncatedRingDetail,
)
from .store import InvalidCursor, Store

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACTS = ROOT / "artifacts" / "fixtures"
NODE_CAP = 300
INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1
logger = logging.getLogger(__name__)
ModelName = Literal["multi_pna_eu", "mega_pna", "mega_pna_ens", "gbt_baseline"]
Limit = Annotated[int, Query(ge=1, le=500)]
Cursor = Annotated[str | None, Query(max_length=4096)]
Timestamp = Annotated[int | None, Query(ge=INT64_MIN, le=INT64_MAX)]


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
    return Metrics.model_validate(metrics)


@asynccontextmanager
async def lifespan(app: FastAPI):
    artifact_dir = Path(os.environ.get("MULENET_ARTIFACTS", DEFAULT_ARTIFACTS)).resolve()
    errors = validate_artifacts(artifact_dir)
    if errors:
        raise RuntimeError("Artifact validation failed:\n" + "\n".join(errors))
    with Store.open(artifact_dir) as store:
        app.state.store = store
        app.state.metrics = load_metrics(artifact_dir, store)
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

    service.add_middleware(
        CORSMiddleware,
        allow_origins=[os.environ.get("MULENET_FRONTEND_ORIGIN", "http://localhost:3000")],
        allow_methods=["GET"],
    )
    return service


def get_store(request: Request) -> Store:
    return request.app.state.store


def get_metrics(request: Request) -> Metrics:
    return request.app.state.metrics


Db = Annotated[Store, Depends(get_store)]
ArtifactMetrics = Annotated[Metrics, Depends(get_metrics)]
app = create_service()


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
