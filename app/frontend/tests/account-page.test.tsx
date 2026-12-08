import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import AccountPage from "../app/accounts/[acct]/page";
import { getApi } from "../lib/api";

vi.mock("../lib/api");
afterEach(cleanup);

test("sends the account key to the API with exactly one layer of URL encoding", async () => {
  vi.mocked(getApi).mockResolvedValue({ ok: false, status: 404, message: "Unknown account" });
  render(await AccountPage({ params: Promise.resolve({ acct: "003%3A80003B0B1" }) }));
  expect(getApi).toHaveBeenCalledWith("/accounts/003%3A80003B0B1");
  expect(screen.getByRole("heading", { level: 1 }).textContent).toBe("Account 003:80003B0B1");
});
