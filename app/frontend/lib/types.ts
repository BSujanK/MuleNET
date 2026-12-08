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
