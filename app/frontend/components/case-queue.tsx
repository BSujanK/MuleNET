"use client";

import { caseStatuses, isEarlyUnavailable, usd } from "../lib/early";
import { count, percent } from "../lib/format";
import { useCursorList } from "../lib/use-api";
import { CaseStatusPill, EarlyRingLink, EarlyUnavailable } from "./early-common";
import { Pagination } from "./pagination";
import { PageHeader, Risk, Status, Table, TableTimestamp } from "./ui";
import { useFitSelects } from "./select-sizer";

export function CaseQueue() {
  const fitSelects = useFitSelects<HTMLDivElement>();
  const { result, retry, filters, updateFilters, pagination } = useCursorList("/early/rings", { sort: "first_alert" });
  const rows = result?.ok ? result.data.items : [];
  const unavailable = result !== undefined && isEarlyUnavailable(result);
  return (
    <>
      <PageHeader
        title="Cases"
        actions={!unavailable && (
          <div className="filters header-filters" role="group" aria-label="Case filters" ref={fitSelects}>
            <label>Status
              <select value={filters.status ?? ""} onChange={(event) => {
                const status = event.target.value;
                updateFilters(status ? { sort: filters.sort, status } : { sort: filters.sort });
              }}>
                <option value="">All statuses</option>
                {caseStatuses.map(([id, label]) => <option key={id} value={id}>{label}</option>)}
              </select>
            </label>
            <label>Sort by
              <select value={filters.sort} onChange={(event) => updateFilters({ ...filters, sort: event.target.value })}>
                <option value="first_alert">First alert, newest first</option><option value="usd">USD moved</option>
                <option value="size">Number of accounts</option><option value="risk">Maximum probability</option>
              </select>
            </label>
          </div>
        )}
      >
        One case for each early ring, from the first alert to the analyst&apos;s decision.
      </PageHeader>
      <div className="glow-panel light-iris panel">
        {!result ? <Status kind="loading">Loading cases…</Status> : !result.ok ? (
          unavailable ? <EarlyUnavailable /> : <Status kind="error" retry={retry}>{result.message}</Status>
        ) : !rows.length ? <Status>No cases match these filters.</Status> : (
          <Table label="Early-warning cases">
            <thead><tr>
              <th scope="col">Ring</th><th scope="col">Status</th><th scope="col">First alert (UTC)</th>
              <th scope="col" className="numeric">Accounts</th><th scope="col" className="numeric">Transfers</th>
              <th scope="col" className="numeric">USD moved</th><th scope="col" className="numeric">Maximum probability</th>
              <th scope="col">Matched pattern</th>
            </tr></thead>
            <tbody>{rows.map((ring) => (
              <tr key={ring.ring_id}>
                <th scope="row"><EarlyRingLink id={ring.ring_id} /></th>
                <td><CaseStatusPill status={ring.status} /></td>
                <td><TableTimestamp value={ring.first_alert_ts} /></td>
                <td className="numeric">{count(ring.n_accounts)}</td><td className="numeric">{count(ring.n_edges)}</td>
                <td className="numeric">{usd(ring.usd)}</td>
                <td className="numeric"><Risk value={ring.max_prob} /></td>
                <td>{ring.matched_type ? <>{ring.matched_type}{ring.overlap !== null && <span className="muted"> · {percent(ring.overlap)}</span>}</> : <span className="muted">Unmatched</span>}</td>
              </tr>
            ))}</tbody>
          </Table>
        )}
        <Pagination {...pagination} size={result?.ok ? rows.length : undefined} />
      </div>
    </>
  );
}
