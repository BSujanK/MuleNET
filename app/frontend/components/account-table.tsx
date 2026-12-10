"use client";

import { count, percent } from "../lib/format";
import { useCursorList } from "../lib/use-api";
import { Pagination } from "./pagination";
import { AccountLink, PageHeader, RingLink, Risk, Status, Table } from "./ui";
import { useFitSelects } from "./select-sizer";

export function AccountTable({ model }: { model: string }) {
  const fitSelects = useFitSelects<HTMLDivElement>();
  const { result, retry, filters, updateFilters, pagination } = useCursorList("/accounts", { sort: "risk_max" });
  const rows = result?.ok ? result.data.items : [];

  return (
    <>
      <PageHeader
        title="Accounts"
        actions={
          <div className="filters header-filters" role="group" aria-label="Account filters" ref={fitSelects}>
            <label>Sort by
              <select value={filters.sort} onChange={(event) => updateFilters({ ...filters, sort: event.target.value })}>
                <option value="risk_max">Maximum risk</option><option value="n_flagged">Flagged transfers</option>
              </select>
            </label>
            <label className="checkbox">
              <input type="checkbox" checked={filters.alerted === "true"} onChange={(event) => {
                updateFilters(event.target.checked ? { sort: filters.sort, alerted: "true" } : { sort: filters.sort });
              }} /> Top 1% alerted only
            </label>
          </div>
        }
      >
        Ranked by risk from <strong>{model}</strong>.
      </PageHeader>
      <div className="glow-panel light-ember panel">
        {!result ? <Status kind="loading">Loading accounts…</Status> : !result.ok ? (
          <Status kind="error" retry={retry}>{result.message}</Status>
        ) : !rows.length ? <Status>No accounts match these filters.</Status> : (
          <Table label="Ranked accounts">
            <thead><tr>
              <th scope="col">Account</th><th scope="col" className="numeric">Maximum risk</th>
              <th scope="col" className="numeric">Mean risk</th><th scope="col" className="numeric">Incoming</th>
              <th scope="col" className="numeric">Outgoing</th><th scope="col" className="numeric">Flagged</th>
              <th scope="col">Alert</th><th scope="col">Ring</th>
            </tr></thead>
            <tbody>{rows.map((row) => (
              <tr key={row.acct_key}>
                <th scope="row"><AccountLink id={row.acct_key} /></th>
                <td className="numeric"><Risk value={row.risk_max} /></td>
                <td className="numeric">{percent(row.risk_mean)}</td>
                <td className="numeric">{count(row.n_in)}</td><td className="numeric">{count(row.n_out)}</td>
                <td className="numeric">{count(row.n_flagged)}</td>
                <td>{row.alerted_1pct ? <span className="badge">Top 1%</span> : <span className="muted">—</span>}</td>
                <td>{row.ring_id === null ? <span className="muted">—</span> : <RingLink id={row.ring_id} />}</td>
              </tr>
            ))}</tbody>
          </Table>
        )}
        <Pagination {...pagination} size={result?.ok ? rows.length : undefined} />
      </div>
    </>
  );
}
