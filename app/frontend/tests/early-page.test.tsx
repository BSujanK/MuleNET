import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, test, vi } from "vitest";
import { EarlyWarning } from "../components/early-warning";
import { EarlyReplay } from "../components/early-replay";
import { timestamp } from "../lib/format";
import { mockApi, summary } from "./early-fixtures";

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

const timeline = { at: summary.window.end_ts, alerts: 7, rings: [], hourly: [] };
const routes = {
  "GET /api/early/summary": { body: summary },
  "GET /api/early/patterns": { body: [] },
  "GET /api/early/timeline": { body: timeline },
};

test("shows the KPIs of the selected row and switches rows when the cadence changes", async () => {
  mockApi(routes);
  render(<EarlyWarning />);
  const kpis = await screen.findByRole("region", { name: "Early warning + context, hourly" });
  expect(within(kpis).getByText("52.3%")).toBeTruthy();
  expect(within(kpis).getByText("95% interval 40.0% to 60.0% ·", { exact: false })).toBeTruthy();
  expect(within(kpis).getByText("5.00 h")).toBeTruthy();
  expect(within(kpis).getByText("105")).toBeTruthy();
  expect(within(kpis).getByText("30 of 45")).toBeTruthy();
  expect(within(kpis).getByText("23.00 h")).toBeTruthy();

  await userEvent.selectOptions(screen.getByLabelText("Alert cadence"), "realtime");
  const realtime = screen.getByRole("region", { name: "Early warning + context, real time" });
  expect(within(realtime).getByText("51.2%")).toBeTruthy();
  expect(within(realtime).getByText("6.00 h")).toBeTruthy();
});

test("marks every GNN row as an upper bound and no causal row", async () => {
  mockApi(routes);
  render(<EarlyWarning />);
  const rows = within(await screen.findByRole("table", { name: "Scorers and cadences compared" })).getAllByRole("row").slice(1);
  expect(rows).toHaveLength(12);
  const noted = rows.filter((row) => /earliness is an upper bound/.test(row.textContent ?? ""));
  expect(noted.map((row) => within(row).getByRole("rowheader").textContent?.startsWith("GNN ensemble (end of window)"))).toEqual([true, true, true, true]);
});

test("shows a dash when a summary value is null", async () => {
  mockApi({
    ...routes,
    "GET /api/early/summary": {
      body: {
        ...summary,
        summary: summary.summary.map((row) => row.scorer === "early_ctx" && row.cadence === "hourly"
          ? { ...row, caught: 0, catch_rate: 0, catch_rate_ci: null, median_lead_hours: null, median_lead_ci: null, median_transfer_share: null }
          : row),
      },
    },
  });
  render(<EarlyWarning />);
  const kpis = await screen.findByRole("region", { name: "Early warning + context, hourly" });
  expect(within(kpis).getByText("No pattern was caught")).toBeTruthy();
  expect(within(kpis).getAllByText("–").length).toBeGreaterThanOrEqual(2);
});

test("loads the replay for the time the slider is moved to", async () => {
  const fetchMock = mockApi(routes);
  render(<EarlyWarning />);
  const slider = await screen.findByLabelText("Replay time");
  await screen.findByText("7");
  const start = String(summary.window.start_ts);
  fetchMock.mockClear();
  fireEvent.change(slider, { target: { value: start } });
  await vi.waitFor(() => expect(fetchMock.mock.calls.map(([url]) => String(url))).toEqual([
    expect.stringContaining(`/api/early/timeline?at=${start}`),
  ]));
});

test("updates the replay ring list while playing even when a snapshot takes longer than one tick", async () => {
  vi.useFakeTimers();
  const start = summary.window.start_ts;
  const end = start + 3 * 3600;
  vi.stubGlobal("fetch", (url: string) => {
    const at = Number(new URL(url).searchParams.get("at"));
    const ring = { ring_id: at === start ? 21 : 22, first_alert_ts: at, formed_ts: at, last_ts: at,
      n_accounts: 3, n_edges: at === start ? 2 : 3, usd: 100, max_prob: 0.9, matched_type: null };
    const response = new Response(JSON.stringify({ at, alerts: ring.n_edges, rings: at === end ? [] : [ring], hourly: [] }));
    return new Promise((resolve) => setTimeout(() => resolve(response), at === end ? 0 : 700));
  });
  render(<EarlyReplay start={start} end={end} />);
  await act(async () => { await vi.advanceTimersByTimeAsync(250); });

  fireEvent.click(screen.getByRole("button", { name: "Play" }));
  await act(async () => { await vi.advanceTimersByTimeAsync(1000); });
  expect(screen.getByRole("link", { name: "Ring 21" })).toBeTruthy();
  expect(screen.getByLabelText("Replay time")).toHaveProperty("value", String(start));

  await act(async () => { await vi.advanceTimersByTimeAsync(450); });
  await act(async () => { await vi.advanceTimersByTimeAsync(800); });
  expect(screen.getByRole("link", { name: "Ring 22" })).toBeTruthy();
  expect(screen.getByLabelText("Replay time")).toHaveProperty("value", String(start + 3600));
  expect(screen.getByRole("button", { name: "Pause" })).toBeTruthy();
});

test("lists replay rings by the time they became rings, one row per fragment, with the hindsight label", async () => {
  const base = summary.window.start_ts;
  const ring = { n_accounts: 3, n_edges: 2, usd: 100, max_prob: 0.9, matched_type: "FAN-IN" };
  mockApi({
    ...routes,
    "GET /api/early/timeline": {
      body: {
        ...timeline,
        rings: [
          { ...ring, ring_id: 3, first_alert_ts: base, formed_ts: base + 3600, last_ts: base + 3600 },
          { ...ring, ring_id: 3, first_alert_ts: base + 60, formed_ts: base + 7200, last_ts: base + 7200, matched_type: null },
          { ...ring, ring_id: 5, first_alert_ts: base + 120, formed_ts: base + 1800, last_ts: base + 1800 },
        ],
      },
    },
  });
  render(<EarlyWarning />);
  const table = await screen.findByRole("table", { name: "Rings active so far" });
  expect(within(table).getByRole("columnheader", { name: "Became a ring (UTC)" })).toBeTruthy();
  expect(within(table).getByRole("columnheader", { name: "Known pattern (hindsight)" })).toBeTruthy();
  const rows = within(table).getAllByRole("row").slice(1);
  expect(rows.map((row) => within(row).getAllByRole("cell")[0].textContent)).toEqual([
    timestamp(base + 7200), timestamp(base + 3600), timestamp(base + 1800),
  ]);
  expect(rows.map((row) => within(row).getByRole("rowheader").textContent)).toEqual(["Ring 3", "Ring 3", "Ring 5"]);
});

test("replaces the page with the build instructions when the artifacts are missing", async () => {
  mockApi({
    "GET /api/early/summary": { status: 404, body: { error: { code: "early_unavailable", message: "Early-warning artifacts are missing." } } },
  });
  render(<EarlyWarning />);
  const message = await screen.findByText(/Early-warning artifacts have not been built/);
  expect(message.textContent).toBe("Early-warning artifacts have not been built. Run python -m ml.early.build <artifacts>.");
  expect(screen.queryByLabelText("Alert cadence")).toBeNull();
});
