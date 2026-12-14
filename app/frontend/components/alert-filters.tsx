"use client";

import { useEffect, useRef, useState, type ChangeEvent, type FormEvent } from "react";
import { modelName } from "../lib/format";
import { useFitSelects } from "./select-sizer";

export function AlertFilters({
  models, defaultModel, formats, onApply, pending = false, succeeded = true,
}: {
  models: string[]; defaultModel: string; formats: string[];
  onApply: (filters: Record<string, string>) => void;
  pending?: boolean;
  succeeded?: boolean;
}) {
  const fitSelects = useFitSelects<HTMLFormElement>();
  const [submitted, setSubmitted] = useState(false);
  const probabilityTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const lastApplied = useRef<string | undefined>(undefined);
  const phase = !submitted ? "idle" : pending ? "loading" : succeeded ? "done" : "idle";

  useEffect(() => () => clearTimeout(probabilityTimer.current), []);

  useEffect(() => {
    if (!submitted || pending) return;
    const timer = setTimeout(() => setSubmitted(false), succeeded ? 680 : 0);
    return () => clearTimeout(timer);
  }, [pending, submitted, succeeded]);

  function apply(form: HTMLFormElement, automatic: boolean) {
    if (!form.checkValidity()) return;
    const filters: Record<string, string> = {};
    for (const [field, value] of new FormData(form)) {
      if (typeof value !== "string" || value === "") continue;
      filters[field] = field === "min_prob" ? String(Number(value) / 100) : value;
    }
    const key = new URLSearchParams(filters).toString();
    if (lastApplied.current === key && (automatic || pending)) return;
    lastApplied.current = key;
    if (!automatic) setSubmitted(true);
    onApply(filters);
  }

  function change(event: ChangeEvent<HTMLFormElement>) {
    const form = event.currentTarget;
    clearTimeout(probabilityTimer.current);
    if (event.target instanceof HTMLInputElement && event.target.name === "min_prob") {
      probabilityTimer.current = setTimeout(() => apply(form, true), 250);
    } else {
      apply(form, true);
    }
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (phase === "loading") return;
    clearTimeout(probabilityTimer.current);
    apply(event.currentTarget, false);
  }

  return (
    <form className="filters" onChange={change} onSubmit={submit} aria-label="Alert filters" ref={fitSelects}>
      <label>Model
        <select name="model" defaultValue={defaultModel}>
          {models.map((model) => <option key={model} value={model}>{modelName(model)}</option>)}
        </select>
      </label>
      <label>Flag rule
        <select name="flagged" defaultValue="threshold">
          <option value="threshold">Validation threshold</option><option value="b01">Top 0.1%</option>
        </select>
      </label>
      <label>Minimum probability (%)
        <input type="number" name="min_prob" min="0" max="100" step="0.1" placeholder="0" />
      </label>
      <label>Payment format
        <select name="pay_format">
          <option value="">All formats</option>
          {formats.map((format) => <option key={format}>{format}</option>)}
        </select>
      </label>
      <label>Label
        <select name="label">
          <option value="">Any label</option><option value="1">Known laundering</option><option value="0">Legitimate</option>
        </select>
      </label>
      <label>Sort by
        <select name="sort">
          <option value="prob">Highest probability</option><option value="ts">Newest first</option>
        </select>
      </label>
      <div className="filter-action">
        <button className={`primary progress-button progress-${phase}`} type="submit"
          aria-label="Apply filters" aria-disabled={phase === "loading"}>
          {phase === "loading" ? <span className="progress-spinner" aria-hidden="true" />
            : phase === "done" ? <svg aria-hidden="true" viewBox="0 0 16 16"><path className="draw-tick" pathLength="1" d="m3 8 3 3 7-7" /></svg>
              : "Apply filters"}
        </button>
        <span className="sr-only" role="status">{phase === "loading" ? "Applying filters" : phase === "done" ? "Filters applied" : ""}</span>
      </div>
    </form>
  );
}
