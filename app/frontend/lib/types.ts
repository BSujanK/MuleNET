export interface Run {
  seed: number;
  epochs_run: number;
  target_epochs: number;
  status: string;
  code_version: string;
  val_f1: number;
  f1_argmax: number;
  f1_tuned: number;
  pr_auc: number;
}

export interface ModelMetrics {
  runs: Run[];
  n_seeds: number;
  preliminary: boolean;
  score_seed: number | null;
  f1_argmax_mean: number;
  f1_argmax_std: number | null;
  f1_tuned_mean: number;
  f1_tuned_std: number | null;
  threshold: number;
  threshold_source: string;
  f1_no_tail_argmax_mean: number;
  f1_no_tail_argmax_std: number | null;
  precision_mean: number;
  recall_mean: number;
  pr_auc_mean: number;
}

export interface RingRecall {
  value: number;
  n_caught: number;
  n_evaluable: number;
  budget: number;
  criterion: string;
  tail_included: boolean;
}

export interface Published {
  f1_mean: number;
  f1_std: number;
  source: string;
}

export interface Metrics {
  schema_version: 2;
  default_model: string;
  tail_cutoff_ts: number;
  models: Record<string, ModelMetrics>;
  rings: Record<"A" | "A_no_tail" | "B" | "B_no_tail", RingRecall> & {
    account_precision_at_1pct: number;
    n_patterns_total: number;
  };
  published: Record<string, Published>;
  flags_by_model: Record<string, { flagged: number; flagged_b01: number }>;
  n_detected_rings: number;
  pay_formats: string[];
  test_start_ts: number | null;
  test_end_ts: number | null;
}

export interface Score {
  model: string;
  prob: number;
  flagged: boolean;
  flagged_b01: boolean;
}

export interface Transaction {
  edge_id: number;
  ts: number;
  from_acct: string;
  from_bank: string;
  to_acct: string;
  to_bank: string;
  amount_paid: number;
  pay_cur: string;
  amount_recv: number;
  recv_cur: string;
  pay_format: string;
  is_laundering: number;
  split: "train" | "val" | "test";
  in_tail: boolean;
}

export type TransactionDetail = Transaction & { scores: Score[] };
export type ScoredTransaction = Transaction & Score;

export interface OverviewSeries {
  start_ts: number | null;
  end_ts: number | null;
  flagged_amount_usd: number;
  items: { ts: number; flagged: number; laundering: number }[];
}

export interface ProbabilityBin {
  start: number;
  end: number;
  count: number;
}

export interface OverviewPatterns {
  model: string;
  ring_count: number;
  alerted_accounts: number;
  total_amount_usd: number | null;
  items: { matched_type: string | null; count: number; total_amount_usd: number | null }[];
}

export interface SearchMatch {
  kind: "account" | "transaction";
  id: string;
}

export interface Account {
  acct_key: string;
  risk_max: number;
  risk_mean: number;
  n_in: number;
  n_out: number;
  n_flagged: number;
  label_touch: number;
  label_sender: number;
  in_pattern: number;
  alerted_1pct: boolean;
  ring_id: number | null;
}

export interface Ring {
  ring_id: number;
  n_accounts: number;
  n_edges: number;
  total_amount_usd: number | null;
  max_risk: number;
  first_ts: number;
  last_ts: number;
  matched_pattern_id: number | null;
  matched_type: string | null;
  overlap: number;
}

export interface RingNode {
  id: string;
  risk: number;
  label_touch: number;
  bank: string;
}

export interface RingEdge {
  id: number;
  source: string;
  target: string;
  amount: number;
  ts: number;
  prob: number | null;
  is_laundering: number;
}

export type RingDetail = { ring: Ring; nodes: RingNode[]; edges: RingEdge[] } & (
  { truncated: true; n_nodes_total: number } | { truncated?: undefined }
);

export interface AccountDetail {
  account: Account;
  edges: TransactionDetail[];
  ring: Ring | null;
}

export interface Page<T> {
  items: T[];
  next_cursor: string | null;
}

export type EarlyScorer = "early_gbt" | "early_ctx" | "mega_pna_ens";
export type EarlyCadence = "realtime" | "hourly" | "daily" | "end_of_window";
export type EarlyCriterion = "edge" | "account";
export type EarlySubset = "all" | "no_tail";
export type CaseStatus = "new" | "investigating" | "escalated" | "closed_confirmed" | "closed_false_positive";
export type CaseLabel = "confirmed" | "false_positive";
export type CaseAction = "status" | "assign" | "note" | "feedback";

export interface EarlySummaryRow {
  scorer: EarlyScorer;
  causal: boolean;
  cadence: EarlyCadence;
  criterion: EarlyCriterion;
  subset: EarlySubset;
  n_patterns: number;
  caught: number;
  catch_rate: number;
  catch_rate_ci: [number, number] | null;
  median_lead_hours: number | null;
  median_lead_ci: [number, number] | null;
  caught_at_start: number;
  median_lead_hours_later: number | null;
  median_transfer_share: number | null;
  median_accounts_at_alert: number | null;
  usd_before_share: number | null;
  caught_within_24h: number | null;
  alerts_per_day: number;
}

export interface EarlyModel {
  name: string;
  threshold: number;
  threshold_low: number;
  val_f1: number;
  test_f1: number;
  test_f1_no_tail: number;
  test_f1_ctx: number;
  precision: number;
  recall: number;
  pr_auc: number;
  n_features: number;
  train_rows: number;
  best_iteration: number;
}

export interface EarlyFeature {
  feature: string;
  label: string;
  gain_share: number;
}

export interface EarlySummary {
  schema_version: number;
  model: EarlyModel;
  features: EarlyFeature[];
  summary: EarlySummaryRow[];
  rings: { n_rings: number; matched: number; watchlist_precision: number; watchlist_base_rate: number };
  window: { start_ts: number; end_ts: number };
  tail_cutoff_ts: number;
}

export interface PatternOutcome {
  scorer: EarlyScorer;
  cadence: EarlyCadence;
  criterion: EarlyCriterion;
  subset: EarlySubset;
  pattern_id: number;
  type: string;
  start_ts: number;
  end_ts: number;
  n_transfers: number;
  n_accounts: number;
  usd_total: number;
  caught: boolean;
  detect_ts: number | null;
  lead_hours: number | null;
  transfers_at_alert: number | null;
  accounts_at_alert: number | null;
  usd_at_alert: number | null;
}

export interface TimelineRing {
  ring_id: number;
  n_accounts: number;
  n_edges: number;
  first_alert_ts: number;
  formed_ts: number;
  last_ts: number;
  usd: number;
  max_prob: number;
  matched_type: string | null;
}

export interface EarlyTimeline {
  at: number;
  alerts: number;
  rings: TimelineRing[];
  hourly: { ts: number; alerts: number }[];
}

export interface EarlyRing {
  ring_id: number;
  n_accounts: number;
  n_edges: number;
  first_alert_ts: number;
  last_ts: number;
  usd: number;
  max_prob: number;
  matched_pattern_id: number | null;
  matched_type: string | null;
  overlap: number | null;
  status: CaseStatus;
}

export interface CaseEvent {
  id: number;
  at: string;
  analyst: string;
  action: CaseAction;
  status: CaseStatus | null;
  label: CaseLabel | null;
  note: string | null;
}

export interface CaseRecord {
  ring_id: number;
  status: CaseStatus;
  assignee: string | null;
  label: CaseLabel | null;
  events: CaseEvent[];
}

export interface CaseEventRequest {
  analyst: string;
  action: CaseAction;
  status?: CaseStatus;
  label?: CaseLabel;
  note?: string;
}

export interface EarlyRingEdge {
  edge_id: number;
  ts: number;
  from: string;
  to: string;
  usd: number | null;
  prob: number;
  flagged: boolean;
  flagged_ctx: boolean;
}

export interface EarlyReason {
  feature: string;
  label: string;
  mean_value: number | null;
  mean_contribution: number;
  n_edges: number;
}

export interface EarlyRingDetail {
  ring: EarlyRing;
  accounts: { acct_key: string; sent: number; received: number }[];
  edges: EarlyRingEdge[];
  growth: { ts: number; accounts: number; usd: number }[];
  reasons: EarlyReason[];
  watchlist: { rank: number; acct_key: string; score: number; links: number; in_pattern: number; has_profile?: boolean }[];
  matched_pattern: { id: number; type: string; overlap: number | null } | null;
  narrative: string;
  case: CaseRecord;
}
