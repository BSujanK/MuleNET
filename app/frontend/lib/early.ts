import type { ApiFailure } from "./api";
import { count, decimal, percent } from "./format";
import type { CaseStatus, EarlyCadence, EarlyCriterion, EarlyScorer, EarlySubset } from "./types";

export const scorers: [EarlyScorer, string][] = [
  ["early_gbt", "Early warning"],
  ["early_ctx", "Early warning + context"],
  ["mega_pna_ens", "GNN ensemble (end of window)"],
];
export const cadences: [EarlyCadence, string][] = [
  ["realtime", "Real time"], ["hourly", "Hourly"], ["daily", "Daily"], ["end_of_window", "End of window"],
];
export const criteria: [EarlyCriterion, string][] = [
  ["edge", "Pattern transfer alerted"], ["account", "Pattern account alerted"],
];
export const subsets: [EarlySubset, string][] = [
  ["all", "All 9–18 Sep"], ["no_tail", "Before the tail"],
];
export const caseStatuses: [CaseStatus, string][] = [
  ["new", "New"], ["investigating", "Investigating"], ["escalated", "Escalated"],
  ["closed_confirmed", "Closed, confirmed"], ["closed_false_positive", "Closed, false positive"],
];

const labelOf = <K extends string>(options: [K, string][], key: K) =>
  options.find(([id]) => id === key)?.[1] ?? key;
export const scorerLabel = (key: EarlyScorer) => labelOf(scorers, key);
export const cadenceLabel = (key: EarlyCadence) => labelOf(cadences, key);
export const statusLabel = (key: CaseStatus) => labelOf(caseStatuses, key);

export const isEarlyUnavailable = (result: { ok: true } | ApiFailure) =>
  !result.ok && result.status === 404 && result.code === "early_unavailable";

const missing = "–";
export const orDash = (value: number | null | undefined, format: (value: number) => string) =>
  value === null || value === undefined ? missing : format(value);

const scoreFormat = new Intl.NumberFormat("en-US", { maximumSignificantDigits: 3 });
export const score = (value: number) => scoreFormat.format(value);

export const hours = (value: number) => `${decimal(value)} h`;
export const interval = (bounds: [number, number] | null, format: (value: number) => string) =>
  bounds ? `${format(bounds[0])} to ${format(bounds[1])}` : missing;

export const percentOrDash = (value: number | null | undefined) => orDash(value, percent);
export const hoursOrDash = (value: number | null | undefined) => orDash(value, hours);
export const countOrDash = (value: number | null | undefined) => orDash(value, count);
export const wholeOrDecimal = (value: number) => (Number.isInteger(value) ? count(value) : decimal(value));

const dollars = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 });
export const usd = (value: number) => dollars.format(value);

export function median(values: number[]) {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const middle = sorted.length >> 1;
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}
