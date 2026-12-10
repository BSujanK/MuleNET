"use client";

import { useEffect, useId, useRef, useState } from "react";
import { postApi } from "../lib/api";
import { caseStatuses, statusLabel } from "../lib/early";
import type { CaseEvent, CaseEventRequest, CaseLabel, CaseRecord, CaseStatus } from "../lib/types";
import { useFitSelects } from "./select-sizer";

const analystKey = "mulenet.analyst";
const labels: [CaseLabel, string][] = [["confirmed", "Confirmed"], ["false_positive", "False positive"]];
const labelText = (label: CaseLabel) => labels.find(([id]) => id === label)?.[1] ?? label;

function describe(event: CaseEvent) {
  switch (event.action) {
    case "status": return event.status ? `Status set to ${statusLabel(event.status)}` : "Status changed";
    case "assign": return `Assigned to ${event.note}`;
    case "feedback": return event.label ? `Labelled ${labelText(event.label)}` : "Feedback recorded";
    case "note": return event.note ?? "";
  }
}

const eventTime = (at: string) => `${at.slice(0, 19).replace("T", " ")} UTC`;

export function CasePanel({ record, onChange }: { record: CaseRecord; onChange: (record: CaseRecord) => void }) {
  const fitSelects = useFitSelects<HTMLDivElement>();
  const id = useId();
  const analyst = useRef<HTMLInputElement>(null);
  const [status, setStatus] = useState<CaseStatus>(record.status);
  const [assignee, setAssignee] = useState(record.assignee ?? "");
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (analyst.current) analyst.current.value = localStorage.getItem(analystKey) ?? "";
  }, []);

  async function send(event: Omit<CaseEventRequest, "analyst">) {
    const name = analyst.current?.value.trim() ?? "";
    if (!name) {
      setError("Enter your name before recording an action.");
      analyst.current?.focus();
      return false;
    }
    setBusy(true);
    setError(null);
    const result = await postApi(`/cases/${record.ring_id}/events`, { analyst: name, ...event });
    setBusy(false);
    if (!result.ok) {
      setError(result.message);
      return false;
    }
    onChange(result.data);
    setStatus(result.data.status);
    return true;
  }

  const events = [...record.events].sort((a, b) => b.id - a.id);
  return (
    <div className="case-panel" ref={fitSelects}>
      <p className="case-summary">
        <span>Assignee: <strong>{record.assignee ?? "nobody yet"}</strong></span>
        <span>Label: <strong>{record.label ? labelText(record.label) : "none yet"}</strong></span>
      </p>
      <div className="filters case-form">
        <label>Your name
          <input ref={analyst} type="text" maxLength={64} autoComplete="name"
            onChange={(event) => localStorage.setItem(analystKey, event.target.value)} />
        </label>
      </div>
      <form className="filters case-form" onSubmit={(event) => {
        event.preventDefault();
        void send({ action: "status", status });
      }}>
        <label>Status
          <select value={status} onChange={(event) => setStatus(event.target.value as CaseStatus)}>
            {caseStatuses.map(([value, text]) => <option key={value} value={value}>{text}</option>)}
          </select>
        </label>
        <button type="submit" disabled={busy}>Update status</button>
      </form>
      <form className="filters case-form" onSubmit={(event) => {
        event.preventDefault();
        void send({ action: "assign", note: assignee.trim() });
      }}>
        <label>Assignee
          <input type="text" value={assignee} maxLength={64} onChange={(event) => setAssignee(event.target.value)} />
        </label>
        <button type="submit" disabled={busy || !assignee.trim()}>Assign</button>
      </form>
      <div className="filters case-form" role="group" aria-label="Analyst feedback">
        {labels.map(([value, text]) => (
          <button type="button" key={value} disabled={busy} aria-pressed={record.label === value}
            onClick={() => void send({ action: "feedback", label: value })}>{text}</button>
        ))}
      </div>
      <form className="case-note" onSubmit={async (event) => {
        event.preventDefault();
        if (await send({ action: "note", note: note.trim() })) setNote("");
      }}>
        <label htmlFor={`${id}-note`}>Note</label>
        <textarea id={`${id}-note`} value={note} maxLength={2000} rows={3} onChange={(event) => setNote(event.target.value)} />
        <button type="submit" disabled={busy || !note.trim()}>Add note</button>
      </form>
      <p className="field-error" role="alert">{error}</p>
      <h3>Case log</h3>
      {events.length ? (
        <ol className="event-log" aria-label="Case log, newest first">
          {events.map((event) => (
            <li key={event.id}>
              <span className="muted"><time className="mono" dateTime={event.at}>{eventTime(event.at)}</time> · {event.analyst}</span>
              <span>{describe(event)}</span>
            </li>
          ))}
        </ol>
      ) : <p className="muted">No actions recorded yet.</p>}
    </div>
  );
}
