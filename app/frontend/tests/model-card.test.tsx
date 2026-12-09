import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import ModelCard from "../app/model/page";
import { getEarlySummary, getMetrics } from "../lib/metrics";
import type { Metrics, ModelMetrics, RingRecall } from "../lib/types";
import { summary } from "./early-fixtures";

vi.mock("../lib/metrics");
afterEach(cleanup);

const model: ModelMetrics = {
  runs: [], n_seeds: 3, preliminary: false, score_seed: null,
  f1_argmax_mean: 68.39, f1_argmax_std: 1.2, f1_tuned_mean: 70.1, f1_tuned_std: 0.8,
  threshold: 0.4, threshold_source: "validation",
  f1_no_tail_argmax_mean: 55.5, f1_no_tail_argmax_std: 2.5,
  precision_mean: 0.8123, recall_mean: 0.6, pr_auc_mean: 0.7456,
};

const ring = (n_caught: number, n_evaluable: number, value: number, criterion: string): RingRecall =>
  ({ value, n_caught, n_evaluable, budget: 3546, criterion, tail_included: true });

const metrics = {
  default_model: "mega_pna",
  models: {
    mega_pna: { ...model, preliminary: true },
    mega_pna_ens: { ...model, n_seeds: 5, f1_argmax_std: null, f1_tuned_std: null, f1_no_tail_argmax_std: null },
  },
  rings: {
    A: ring(175, 183, 0.9563, "At least 50% of the pattern's accounts are alerted"),
    A_no_tail: ring(90, 100, 0.9, "At least 50% of the pattern's accounts are alerted"),
    B: ring(150, 183, 0.8197, "At least one account is alerted"),
    B_no_tail: ring(80, 100, 0.8, "At least one account is alerted"),
    account_precision_at_1pct: 0.3897,
    n_patterns_total: 370,
  },
  published: { mega_pna: { f1_mean: 72.1, f1_std: 0.5, source: "MEGA paper" } },
} as unknown as Metrics;

async function renderCard() {
  vi.mocked(getMetrics).mockResolvedValue({ ok: true, data: metrics });
  vi.mocked(getEarlySummary).mockResolvedValue({ ok: true, data: summary });
  render(await ModelCard());
}

test("lists each model's seeds, F1 scores and threshold, leaving out a missing standard deviation", async () => {
  await renderCard();
  const rows = within(screen.getByRole("table", { name: "Model results on the test days" })).getAllByRole("row");
  const cells = (row: HTMLElement) => within(row).getAllByRole("cell").map((cell) => cell.textContent);
  expect(cells(rows[1])).toEqual(["3 seeds · Preliminary", "68.39 ± 1.20", "70.10 ± 0.80", "55.50 ± 2.50", "0.81", "0.60", "0.75", "0.40"]);
  expect(cells(rows[2])).toEqual(["5 seeds", "68.39", "70.10", "55.50", "0.81", "0.60", "0.75", "0.40"]);
  expect(within(rows[2]).getByRole("rowheader").textContent).toBe("MEGA-PNA ensemble (mean of 5 seeds)");
});

test("shows ring recall with and without the tail and the account precision", async () => {
  await renderCard();
  const rows = within(screen.getByRole("table", { name: "Ring recall" })).getAllByRole("row");
  expect(within(rows[1]).getAllByRole("cell").map((cell) => cell.textContent)).toEqual([
    "At least 50% of the pattern's accounts are alerted", "175 of 183 (95.6%)", "90 of 100 (90.0%)",
  ]);
  expect(within(rows[2]).getByRole("rowheader").textContent).toBe("Recipe B");
  expect(screen.getByText(/Account precision at 1%/).textContent).toBe("Account precision at 1%: 39.0%");
});

test("names the MEGA-PNA published row after the paper", async () => {
  await renderCard();
  const row = within(screen.getByRole("table", { name: "Published comparison" })).getAllByRole("row")[1];
  expect(within(row).getByRole("rowheader").textContent).toBe("MEGA-PNA (best GNN in the MEGA paper)");
});

test("lists the early-warning model's scores and its ten strongest features", async () => {
  await renderCard();
  const scores = within(screen.getByRole("table", { name: "Early-warning model results on the test days" })).getAllByRole("row")[1];
  expect(within(scores).getAllByRole("cell").map((cell) => cell.textContent))
    .toEqual(["52.40", "47.10", "58.90", "0.61", "0.46", "0.52", "0.31", "0.12"]);
  const features = within(screen.getByRole("table", { name: "Early-warning features by gain share" })).getAllByRole("row").slice(1);
  expect(features).toHaveLength(10);
  expect(within(features[0]).getByRole("rowheader").textContent).toBe("Feature 0");
  expect(screen.getByText(/only uses transfers that happened before each scored transfer/)).toBeTruthy();
});

test("explains how to build the early-warning artifacts when they are missing and keeps the other sections", async () => {
  vi.mocked(getMetrics).mockResolvedValue({ ok: true, data: metrics });
  vi.mocked(getEarlySummary).mockResolvedValue({ ok: false, status: 404, code: "early_unavailable", message: "missing" });
  render(await ModelCard());
  const section = screen.getByRole("region", { name: "Early-warning model" });
  expect(section.textContent).toContain("Early-warning artifacts have not been built.");
  expect(screen.getByRole("table", { name: "Ring recall" })).toBeTruthy();
});
