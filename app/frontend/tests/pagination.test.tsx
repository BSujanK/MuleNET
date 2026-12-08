import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, test, vi } from "vitest";
import { Pagination } from "../components/pagination";
import { useCursorList } from "../lib/use-api";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function AccountPager() {
  const { result, pagination, updateFilters } = useCursorList("/accounts", { sort: "risk_max" });
  return (
    <>
      <button type="button" onClick={() => updateFilters({ sort: "n_flagged" })}>Sort by flagged</button>
      <Pagination {...pagination} size={result?.ok ? result.data.items.length : undefined} />
    </>
  );
}

test("follows opaque cursors and resets to the first page when filters change", async () => {
  const user = userEvent.setup();
  const queries: URLSearchParams[] = [];
  vi.stubGlobal("fetch", vi.fn(async (url: string) => {
    const query = new URL(url).searchParams;
    queries.push(query);
    return Response.json({ items: [{}], next_cursor: query.has("cursor") ? null : "opaque+cursor" });
  }));

  render(<AccountPager />);
  const next = screen.getByRole<HTMLButtonElement>("button", { name: "Next" });
  const previous = screen.getByRole<HTMLButtonElement>("button", { name: "Previous" });
  expect(previous.disabled).toBe(true);
  await waitFor(() => expect(next.disabled).toBe(false));
  await user.click(next);
  await waitFor(() => expect(screen.getByRole("status").textContent).toContain("Page 2"));
  expect(queries[1].get("cursor")).toBe("opaque+cursor");
  expect(next.disabled).toBe(true);

  await user.click(previous);
  await waitFor(() => expect(next.disabled).toBe(false));
  expect(queries[2].has("cursor")).toBe(false);
  await user.click(next);
  await user.click(screen.getByRole("button", { name: "Sort by flagged" }));
  await waitFor(() => expect(screen.getByRole("status").textContent).toContain("Page 1"));
  expect(queries.at(-1)?.get("sort")).toBe("n_flagged");
  expect(queries.at(-1)?.has("cursor")).toBe(false);
  expect(previous.disabled).toBe(true);
});
