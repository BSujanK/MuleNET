import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import AccountPage from "../app/accounts/[acct]/page";
import { getApi } from "../lib/api";
import type { AccountDetail, Metrics } from "../lib/types";

vi.mock("../lib/api");
vi.mock("../components/transfer-graph", () => ({ TransferGraph: () => null }));
afterEach(cleanup);

test("sends the account key to the API with exactly one layer of URL encoding", async () => {
  vi.mocked(getApi).mockResolvedValue({ ok: false, status: 404, message: "Unknown account" });
  render(await AccountPage({ params: Promise.resolve({ acct: "003%3A80003B0B1" }) }));
  expect(getApi).toHaveBeenCalledWith("/accounts/003%3A80003B0B1");
  expect(screen.getByRole("heading", { level: 1 }).textContent).toBe("Account 003:80003B0B1");
});

test("renders only the requested page of an account's transfer records", async () => {
  const acct = "003:80003B0B1";
  const detail: AccountDetail = {
    account: { acct_key: acct, risk_max: 0.9, risk_mean: 0.5, n_in: 0, n_out: 51, n_flagged: 0,
      label_touch: 0, label_sender: 0, in_pattern: 0, alerted_1pct: false, ring_id: null },
    edges: Array.from({ length: 51 }, (_, index) => ({
      edge_id: index + 1, ts: 1_662_681_600 - index, from_acct: "80003B0B1", from_bank: "003", to_acct: "A", to_bank: "004",
      amount_paid: 10, pay_cur: "USD", amount_recv: 10, recv_cur: "USD", pay_format: "ACH",
      is_laundering: 0, split: "test", in_tail: false, scores: [],
    })),
    ring: null,
  };
  vi.mocked(getApi).mockImplementation(async (endpoint) => ({
    ok: true, data: endpoint === "/metrics" ? { default_model: "mega_pna_ens" } as Metrics : detail,
  }));
  render(await AccountPage({ params: Promise.resolve({ acct }), searchParams: Promise.resolve({ page: "2" }) }));

  const table = within(screen.getByRole("table", { name: "Account transfers" }));
  expect(table.getAllByRole("rowheader").map((cell) => within(cell).getByRole("link").textContent)).toEqual(["51"]);
  expect(screen.getByRole("link", { name: "Previous" }).getAttribute("href")).toBe("/accounts/003%3A80003B0B1#transfers");
});
