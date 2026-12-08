"use client";

import type { FormEvent } from "react";
import { modelName } from "../lib/format";

export function AlertFilters({
  models, defaultModel, formats, onApply,
}: {
  models: string[]; defaultModel: string; formats: string[];
  onApply: (filters: Record<string, string>) => void;
}) {
  function apply(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const filters: Record<string, string> = {};
    for (const [field, value] of form) {
      if (typeof value !== "string" || value === "") continue;
      filters[field] = field === "min_prob" ? String(Number(value) / 100) : value;
    }
    onApply(filters);
  }

  return (
    <form className="filters" onSubmit={apply} aria-label="Alert filters">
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
      <button className="primary" type="submit">Apply filters</button>
    </form>
  );
}
