import { vi } from "vitest";
import type { EarlyScorer, EarlySummary, EarlySummaryRow } from "../lib/types";

export const scorerKeys: EarlyScorer[] = ["early_gbt", "early_ctx", "mega_pna_ens"];
export const cadenceKeys = ["realtime", "hourly", "daily", "end_of_window"] as const;

const row = (scorer: EarlyScorer, cadence: (typeof cadenceKeys)[number], index: number): EarlySummaryRow => ({
  scorer, causal: scorer !== "mega_pna_ens", cadence, criterion: "edge", subset: "all",
  n_patterns: 86, caught: 40 + index, catch_rate: (40 + index) / 86,
  catch_rate_ci: [0.4, 0.6], median_lead_hours: 10 - index, median_lead_ci: [5, 15],
  caught_at_start: 30, median_lead_hours_later: 18 + index,
  median_transfer_share: 0.4, median_accounts_at_alert: 3.5, usd_before_share: 0.25,
  caught_within_24h: 0.5, alerts_per_day: 100 + index,
});

export const summary: EarlySummary = {
  schema_version: 1,
  model: {
    name: "early_gbt", threshold: 0.31, threshold_low: 0.12, val_f1: 55, test_f1: 52.4, test_f1_no_tail: 47.1,
    test_f1_ctx: 58.9, precision: 0.61, recall: 0.46, pr_auc: 0.52, n_features: 12, train_rows: 100, best_iteration: 80,
  },
  features: Array.from({ length: 12 }, (_, index) => ({
    feature: `f${index}`, label: `Feature ${index}`, gain_share: (12 - index) / 78,
  })),
  summary: scorerKeys.flatMap((scorer, s) => cadenceKeys.map((cadence, c) => row(scorer, cadence, s * 4 + c))),
  rings: { n_rings: 5, matched: 3, watchlist_precision: 0.2, watchlist_base_rate: 0.01 },
  window: { start_ts: 1_662_681_600, end_ts: 1_662_681_600 + 3 * 3600 },
  tail_cutoff_ts: 1_662_681_600,
};

export function mockApi(routes: Record<string, { status?: number; body: unknown }>) {
  const fetchMock = vi.fn(async (url: string | URL | Request, init?: RequestInit) => {
    const path = new URL(String(url)).pathname;
    const route = routes[`${init?.method ?? "GET"} ${path}`];
    if (!route) return new Response(JSON.stringify({ error: { code: "not_found", message: `No mock for ${path}` } }), { status: 404 });
    return new Response(JSON.stringify(route.body), { status: route.status ?? 200 });
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}
