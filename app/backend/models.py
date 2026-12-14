"""Response models for the read-only analyst API."""

from typing import Annotated, Literal, Self
import unicodedata

from pydantic import (
    BaseModel, ConfigDict, Field, StringConstraints, ValidationInfo, field_validator, model_validator,
)

from ml.early.contract import CASE_ACTIONS, CASE_LABELS, CASE_STATUSES

CaseStatus = Literal[*CASE_STATUSES]
CaseLabel = Literal[*CASE_LABELS]
CaseAction = Literal[*CASE_ACTIONS]
ACTION_FIELD = {"status": "status", "feedback": "label", "note": "note", "assign": "note"}


class Health(BaseModel):
    status: Literal["ok"]


class Run(BaseModel):
    seed: int
    epochs_run: int
    target_epochs: int
    status: str
    code_version: str
    val_f1: float
    f1_argmax: float
    f1_tuned: float
    pr_auc: float


class ModelMetrics(BaseModel):
    runs: list[Run]
    n_seeds: int
    preliminary: bool
    score_seed: int | None
    f1_argmax_mean: float
    f1_argmax_std: float | None
    f1_tuned_mean: float
    f1_tuned_std: float | None
    threshold: float
    threshold_source: str
    f1_no_tail_argmax_mean: float
    f1_no_tail_argmax_std: float | None
    precision_mean: float
    recall_mean: float
    pr_auc_mean: float


class RingRecall(BaseModel):
    value: float
    n_caught: int
    n_evaluable: int
    budget: int
    criterion: str
    tail_included: bool


class RingMetrics(BaseModel):
    A: RingRecall
    A_no_tail: RingRecall
    B: RingRecall
    B_no_tail: RingRecall
    account_precision_at_1pct: float
    n_patterns_total: int


class Published(BaseModel):
    f1_mean: float
    f1_std: float
    source: str


class FlagCounts(BaseModel):
    flagged: int
    flagged_b01: int


class Metrics(BaseModel):
    schema_version: Literal[2]
    default_model: str
    tail_cutoff_ts: int
    models: dict[str, ModelMetrics]
    rings: RingMetrics
    published: dict[str, Published]
    flags_by_model: dict[str, FlagCounts]
    n_detected_rings: int
    pay_formats: list[str]
    test_start_ts: int | None
    test_end_ts: int | None


class Score(BaseModel):
    model: str
    prob: float
    flagged: bool
    flagged_b01: bool


class Transaction(BaseModel):
    edge_id: int
    ts: int
    from_acct: str
    from_bank: str
    to_acct: str
    to_bank: str
    amount_paid: float
    pay_cur: str
    amount_recv: float
    recv_cur: str
    pay_format: str
    is_laundering: int
    split: str
    in_tail: bool


class ScoredTransaction(Transaction, Score):
    pass


class OverviewBucket(BaseModel):
    ts: int
    flagged: int
    laundering: int


class OverviewSeries(BaseModel):
    start_ts: int | None
    end_ts: int | None
    flagged_amount_usd: float
    items: list[OverviewBucket]


class ProbabilityBin(BaseModel):
    start: float
    end: float
    count: int


class PatternGroup(BaseModel):
    matched_type: str | None
    count: int
    total_amount_usd: float | None


class OverviewPatterns(BaseModel):
    model: str
    ring_count: int
    alerted_accounts: int
    total_amount_usd: float | None
    items: list[PatternGroup]


class SearchMatch(BaseModel):
    kind: Literal["account", "transaction"]
    id: str


class TransactionDetail(Transaction):
    scores: list[Score]


class Account(BaseModel):
    acct_key: str
    risk_max: float
    risk_mean: float
    n_in: int
    n_out: int
    n_flagged: int
    label_touch: int
    label_sender: int
    in_pattern: int
    alerted_1pct: bool
    ring_id: int | None


class Ring(BaseModel):
    ring_id: int
    n_accounts: int
    n_edges: int
    total_amount_usd: float | None
    max_risk: float
    first_ts: int
    last_ts: int
    matched_pattern_id: int | None
    matched_type: str | None
    overlap: float


class AccountDetail(BaseModel):
    account: Account
    edges: list[TransactionDetail]
    ring: Ring | None


class RingNode(BaseModel):
    id: str
    risk: float
    label_touch: int
    bank: str


class RingEdge(BaseModel):
    id: int
    source: str
    target: str
    amount: float
    ts: int
    prob: float | None
    is_laundering: int


class RingDetail(BaseModel):
    ring: Ring
    nodes: list[RingNode]
    edges: list[RingEdge]


class TruncatedRingDetail(RingDetail):
    truncated: Literal[True]
    n_nodes_total: int


class EarlyRing(BaseModel):
    ring_id: int
    n_accounts: int
    n_edges: int
    first_alert_ts: int
    last_ts: int
    usd: float
    max_prob: float
    matched_pattern_id: int | None
    matched_type: str | None
    overlap: float | None
    status: CaseStatus


class TimelineRing(BaseModel):
    ring_id: int
    n_accounts: int
    n_edges: int
    first_alert_ts: int
    formed_ts: int
    last_ts: int
    usd: float
    max_prob: float
    matched_type: str | None


class HourlyAlerts(BaseModel):
    ts: int
    alerts: int


class EarlyTimeline(BaseModel):
    at: int
    alerts: int
    rings: list[TimelineRing]
    hourly: list[HourlyAlerts]


class Earliness(BaseModel):
    scorer: str
    cadence: str
    criterion: str
    subset: str
    pattern_id: int
    type: str
    start_ts: int
    end_ts: int
    n_transfers: int
    n_accounts: int
    usd_total: float
    caught: bool
    detect_ts: int | None
    lead_hours: float | None
    transfers_at_alert: int | None
    accounts_at_alert: int | None
    usd_at_alert: float | None


class RingAccount(BaseModel):
    acct_key: str
    sent: int
    received: int


class EarlyEdge(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    edge_id: int
    ts: int
    from_: str = Field(alias="from")
    to: str
    usd: float | None
    prob: float
    flagged: bool
    flagged_ctx: bool


class GrowthPoint(BaseModel):
    ts: int
    accounts: int
    usd: float


class RingReason(BaseModel):
    feature: str
    label: str
    mean_value: float | None
    mean_contribution: float
    n_edges: int


class WatchlistAccount(BaseModel):
    rank: int
    acct_key: str
    score: float
    links: int
    in_pattern: int
    has_profile: bool


class MatchedPattern(BaseModel):
    id: int
    type: str
    overlap: float | None


class CaseEvent(BaseModel):
    id: int
    at: str
    analyst: str
    action: CaseAction
    status: CaseStatus | None
    label: CaseLabel | None
    note: str | None


class Case(BaseModel):
    ring_id: int
    status: CaseStatus
    assignee: str | None
    label: CaseLabel | None
    events: list[CaseEvent]


class CaseEventIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    analyst: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]
    action: CaseAction
    status: CaseStatus | None = None
    label: CaseLabel | None = None
    note: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)] | None = None

    @field_validator("analyst", "note")
    @classmethod
    def reject_control_characters(cls, value: str | None, info: ValidationInfo) -> str | None:
        allowed = "\n\t" if info.field_name == "note" else ""
        if value is not None and any(unicodedata.category(c) == "Cc" and c not in allowed for c in value):
            raise ValueError("must not contain control characters")
        return value

    @model_validator(mode="after")
    def carry_only_the_field_of_the_action(self) -> Self:
        field = ACTION_FIELD[self.action]
        for name in ("status", "label", "note"):
            present = getattr(self, name) is not None
            if present and name != field:
                raise ValueError(f"{name} is not allowed for a {self.action} action")
            if not present and name == field:
                raise ValueError(f"{name} is required for a {self.action} action")
        return self


class EarlyRingDetail(BaseModel):
    ring: EarlyRing
    accounts: list[RingAccount]
    edges: list[EarlyEdge]
    growth: list[GrowthPoint]
    reasons: list[RingReason]
    watchlist: list[WatchlistAccount]
    matched_pattern: MatchedPattern | None
    narrative: str
    case: Case


class Page[T](BaseModel):
    items: list[T]
    next_cursor: str | None


class Error(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: Error
