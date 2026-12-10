"use client";

import { useState } from "react";
import {
  cadenceLabel, cadences, countOrDash, criteria, hours, hoursOrDash, isEarlyUnavailable, median, percentOrDash,
  scorerLabel, scorers, subsets, usd, interval, wholeOrDecimal,
} from "../lib/early";
import { count, percent } from "../lib/format";
import { useApi } from "../lib/use-api";
import type {
  EarlyCadence, EarlyCriterion, EarlyScorer, EarlySubset, EarlySummary, EarlySummaryRow, PatternOutcome,
} from "../lib/types";
import { EarlyUnavailable } from "./early-common";
import { EarlyReplay } from "./early-replay";
import { PageHeader, Status, Table, TableTimestamp } from "./ui";
import { useFitSelects } from "./select-sizer";

type Choices = { scorer: EarlyScorer; cadence: EarlyCadence; criterion: EarlyCriterion; subset: EarlySubset };

function Choice<K extends string>({ label, value, options, onChange }: {
  label: string; value: K; options: [K, string][]; onChange: (value: K) => void;
}) {
  return (
    <label>{label}
      <select value={value} onChange={(event) => onChange(event.target.value as K)}>
        {options.map(([id, text]) => <option key={id} value={id}>{text}</option>)}
      </select>
    </label>
  );
}

export function EarlyWarning() {
  const fitSelects = useFitSelects<HTMLDivElement>();
  const summary = useApi("/early/summary");
  const [choices, setChoices] = useState<Choices>({
    scorer: "early_ctx", cadence: "hourly", criterion: "edge", subset: "all",
  });
  const set = <P extends keyof Choices>(key: P) => (value: Choices[P]) => setChoices((previous) => ({ ...previous, [key]: value }));
  const result = summary.result;
  const data = result?.ok ? result.data : null;

  return (
    <>
      <PageHeader
        title="Early warning"
        actions={data && (
          <div className="filters header-filters" role="group" aria-label="Early-warning controls" ref={fitSelects}>
            <Choice label="Scorer" value={choices.scorer} options={scorers} onChange={set("scorer")} />
            <Choice label="Alert cadence" value={choices.cadence} options={cadences} onChange={set("cadence")} />
            <Choice label="Detected when" value={choices.criterion} options={criteria} onChange={set("criterion")} />
            <Choice label="Patterns" value={choices.subset} options={subsets} onChange={set("subset")} />
          </div>
        )}
      >
        How soon each laundering pattern is flagged, and how much of it had already happened by then.
      </PageHeader>
      {!result ? <Status kind="loading">Loading early-warning results…</Status> : !result.ok ? (
        isEarlyUnavailable(result) ? <EarlyUnavailable /> : <Status kind="error" retry={summary.retry}>{result.message}</Status>
      ) : data && <Results data={data} choices={choices} />}
    </>
  );
}

function Results({ data, choices }: { data: EarlySummary; choices: Choices }) {
  const row = data.summary.find((candidate) => candidate.scorer === choices.scorer && candidate.cadence === choices.cadence
    && candidate.criterion === choices.criterion && candidate.subset === choices.subset);
  return (
    <>
      <section className="glow-panel light-emerald panel" aria-labelledby="early-kpis">
        <h2 id="early-kpis">{scorerLabel(choices.scorer)}, {cadenceLabel(choices.cadence).toLowerCase()}</h2>
        {row ? <Kpis row={row} /> : <Status>No results were recorded for this combination.</Status>}
      </section>
      <section className="glow-panel light-cobalt panel" aria-labelledby="early-compare">
        <h2 id="early-compare">Scorers and cadences compared</h2>
        <p className="section-note">Every row uses the same patterns and the same detection rule, so the rows are comparable.</p>
        <Comparison data={data} choices={choices} />
      </section>
      <EarlyReplay start={data.window.start_ts} end={data.window.end_ts} />
      <PatternSection choices={choices} />
    </>
  );
}

function Kpis({ row }: { row: EarlySummaryRow }) {
  return (
    <>
      <div className="kpi-grid">
        <div>
          <p className="kpi-label">Catch rate</p>
          <p className="kpi-value">{percent(row.catch_rate)}</p>
          <p className="kpi-note">
            95% interval {interval(row.catch_rate_ci, percent)} · <span className="mono">{count(row.caught)}</span> of <span className="mono">{count(row.n_patterns)}</span> patterns
          </p>
        </div>
        <div>
          <p className="kpi-label">Median hours from a ring&apos;s first transfer to its first alert</p>
          <p className="kpi-value">{hoursOrDash(row.median_lead_hours)}</p>
          <p className="kpi-note">{row.median_lead_hours === null ? "No pattern was caught" : `95% interval ${interval(row.median_lead_ci, hours)}`}</p>
        </div>
      </div>
      <dl className="inline-facts overview-facts">
        <div><dt>Caught on the pattern&apos;s first transfer</dt><dd className="mono">{count(row.caught_at_start)} of {count(row.caught)}</dd></div>
        <div><dt>Median hours to the alert for the rest</dt><dd className="mono">{hoursOrDash(row.median_lead_hours_later)}</dd></div>
        <div><dt>Median share of transfers already made at the alert</dt><dd className="mono">{percentOrDash(row.median_transfer_share)}</dd></div>
        <div><dt>Median accounts involved at the alert</dt><dd className="mono">{row.median_accounts_at_alert === null ? "–" : wholeOrDecimal(row.median_accounts_at_alert)}</dd></div>
        <div><dt>USD moved before the alert, as a share</dt><dd className="mono">{percentOrDash(row.usd_before_share)}</dd></div>
        <div><dt>Caught within 24 hours</dt><dd className="mono">{percentOrDash(row.caught_within_24h)}</dd></div>
        <div><dt>Alerts per day</dt><dd className="mono">{count(Math.round(row.alerts_per_day))}</dd></div>
      </dl>
    </>
  );
}

function Comparison({ data, choices }: { data: EarlySummary; choices: Choices }) {
  return (
    <Table label="Scorers and cadences compared">
      <thead><tr>
        <th scope="col">Scorer</th><th scope="col">Cadence</th>
        <th scope="col" className="numeric">Catch rate</th><th scope="col" className="numeric">Median lead (h)</th>
        <th scope="col" className="numeric">Median transfer share</th><th scope="col" className="numeric">Alerts per day</th>
      </tr></thead>
      <tbody>{scorers.flatMap(([scorer]) => cadences.map(([cadence]) => {
        const row = data.summary.find((candidate) => candidate.scorer === scorer && candidate.cadence === cadence
          && candidate.criterion === choices.criterion && candidate.subset === choices.subset);
        const selected = scorer === choices.scorer && cadence === choices.cadence;
        return (
          <tr key={`${scorer}:${cadence}`} className={selected ? "selected-row" : undefined} aria-current={selected || undefined}>
            <th scope="row">
              {scorerLabel(scorer)}
              {row && !row.causal && <small className="row-note">Scores used transfers from later in the window, so its earliness is an upper bound.</small>}
            </th>
            <td>{cadenceLabel(cadence)}</td>
            <td className="numeric">{percentOrDash(row?.catch_rate)}</td>
            <td className="numeric">{hoursOrDash(row?.median_lead_hours)}</td>
            <td className="numeric">{percentOrDash(row?.median_transfer_share)}</td>
            <td className="numeric">{row ? count(Math.round(row.alerts_per_day)) : "–"}</td>
          </tr>
        );
      }))}</tbody>
    </Table>
  );
}

function PatternSection({ choices }: { choices: Choices }) {
  const query = new URLSearchParams(choices).toString();
  const { result, retry } = useApi("/early/patterns", query);
  const rows = result?.ok ? result.data : [];
  const types = [...Map.groupBy(rows, (pattern) => pattern.type)].sort(([a], [b]) => a.localeCompare(b));
  return (
    <section className="glow-panel light-iris panel" aria-labelledby="early-patterns">
      <h2 id="early-patterns">Patterns</h2>
      {!result ? <Status kind="loading">Loading patterns…</Status> : !result.ok ? (
        <Status kind="error" retry={retry}>{result.message}</Status>
      ) : !rows.length ? <Status>No patterns match these controls.</Status> : (
        <>
          <p className="section-note">Median hours from a pattern&apos;s first transfer to detection, by pattern type.</p>
          <dl className="inline-facts type-lead">
            {types.map(([type, group]) => (
              <div key={type}>
                <dt>{type}</dt>
                <dd className="mono">{hoursOrDash(median(group.flatMap((pattern) => pattern.lead_hours ?? [])))}</dd>
                <dd className="muted"><span className="mono">{group.filter((pattern) => pattern.caught).length}</span> of <span className="mono">{group.length}</span> caught</dd>
              </div>
            ))}
          </dl>
          <PatternTable rows={rows} />
        </>
      )}
    </section>
  );
}

function PatternTable({ rows }: { rows: PatternOutcome[] }) {
  return (
    <Table label="Pattern outcomes">
      <thead><tr>
        <th scope="col">Type</th><th scope="col">Start (UTC)</th><th scope="col">Caught</th>
        <th scope="col" className="numeric">Lead (h)</th><th scope="col" className="numeric">Transfers made at alert</th>
        <th scope="col" className="numeric">Accounts at alert</th><th scope="col" className="numeric">USD at alert</th>
      </tr></thead>
      <tbody>{rows.map((pattern) => (
        <tr key={pattern.pattern_id}>
          <th scope="row">{pattern.type}</th>
          <td><TableTimestamp value={pattern.start_ts} /></td>
          <td>{pattern.caught ? "Yes" : "No"}</td>
          <td className="numeric">{hoursOrDash(pattern.lead_hours)}</td>
          <td className="numeric">{pattern.transfers_at_alert === null ? "–" : `${count(pattern.transfers_at_alert)} of ${count(pattern.n_transfers)} (${percent(pattern.transfers_at_alert / pattern.n_transfers)})`}</td>
          <td className="numeric">{countOrDash(pattern.accounts_at_alert)}</td>
          <td className="numeric">{pattern.usd_at_alert === null ? "–" : usd(pattern.usd_at_alert)}</td>
        </tr>
      ))}</tbody>
    </Table>
  );
}
