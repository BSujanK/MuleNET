import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { afterEach, expect, test, vi } from "vitest";
import { CasePanel } from "../components/case-panel";
import type { CaseRecord } from "../lib/types";
import { mockApi } from "./early-fixtures";

afterEach(() => {
  cleanup();
  localStorage.clear();
  vi.unstubAllGlobals();
});

const opened: CaseRecord = {
  ring_id: 7, status: "new", assignee: null, label: null,
  events: [{ id: 1, at: "2026-12-01T09:00:00Z", analyst: "Asha", action: "note", status: null, label: null, note: "Opened" }],
};

function Harness() {
  const [record, setRecord] = useState(opened);
  return <CasePanel record={record} onChange={setRecord} />;
}

test("posts the status change with the analyst's name and shows the returned event first", async () => {
  const user = userEvent.setup();
  const fetchMock = mockApi({
    "POST /api/cases/7/events": {
      body: {
        ...opened, status: "escalated",
        events: [...opened.events, { id: 2, at: "2026-12-01T10:30:00Z", analyst: "Ravi", action: "status", status: "escalated", label: null, note: null }],
      },
    },
  });
  render(<Harness />);
  await user.type(screen.getByLabelText("Your name"), "Ravi");
  await user.selectOptions(screen.getByLabelText("Status"), "escalated");
  await user.click(screen.getByRole("button", { name: "Update status" }));

  const [, init] = fetchMock.mock.calls[0];
  expect(init?.method).toBe("POST");
  expect(JSON.parse(String(init?.body))).toEqual({ analyst: "Ravi", action: "status", status: "escalated" });
  const log = await screen.findByRole("list", { name: "Case log, newest first" });
  const entries = within(log).getAllByRole("listitem").map((item) => item.textContent);
  expect(entries[0]).toContain("Status set to Escalated");
  expect(entries[1]).toContain("Opened");
  expect(localStorage.getItem("mulenet.analyst")).toBe("Ravi");
});

test("refuses an action without an analyst name", async () => {
  const fetchMock = mockApi({});
  render(<Harness />);
  await userEvent.click(screen.getByRole("button", { name: "Confirmed" }));
  expect(fetchMock).not.toHaveBeenCalled();
  expect(screen.getByRole("alert").textContent).toBe("Enter your name before recording an action.");
});

test("shows the API's validation message inline and keeps the log unchanged", async () => {
  const user = userEvent.setup();
  mockApi({
    "POST /api/cases/7/events": { status: 400, body: { error: { code: "bad_request", message: "note: String should have at most 2000 characters" } } },
  });
  render(<Harness />);
  await user.type(screen.getByLabelText("Your name"), "Ravi");
  await user.type(screen.getByLabelText("Note"), "Seen before");
  await user.click(screen.getByRole("button", { name: "Add note" }));
  expect((await screen.findByRole("alert")).textContent).toBe("note: String should have at most 2000 characters");
  expect(screen.getAllByRole("listitem")).toHaveLength(1);
});
