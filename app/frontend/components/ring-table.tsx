"use client";

import { count, percent } from "../lib/format";
import { useCursorList } from "../lib/use-api";
import { Pagination } from "./pagination";
import { PageHeader, RingLink, Risk, Status, Table, TableTimestamp } from "./ui";
import { useFitSelects } from "./select-sizer";

export function RingTable({ model }: { model: string }) {
  const fitSelects = useFitSelects<HTMLDivElement>();
  const { result, retry, filters, updateFilters, pagination } = useCursorList("/rings", { sort: "max_risk" });
  const rows = result?.ok ? result.data.items : [];
  return (
    <>
      <PageHeader
        title="Rings"
        actions={
          <div className="filters header-filters" role="group" aria-label="Ring filters" ref={fitSelects}>
            <label>Sort by
              <select value={filters.sort} onChange={(event) => updateFilters({ ...filters, sort: event.target.value })}>
                <option value="max_risk">Maximum risk</option><option value="n_accounts">Number of accounts</option>
              </select>
            </label>
            <label>Pattern match
              <select value={filters.matched ?? ""} onChange={(event) => {
                const matched = event.target.value;
                updateFilters(matched ? { sort: filters.sort, matched } : { sort: filters.sort });
              }}>
                <option value="">All rings</option><option value="true">Matched</option><option value="false">Unmatched</option>
              </select>
            </label>
          </div>
        }
      >
        Groups scored by <strong>{model}</strong>.
      </PageHeader>
      <div className="glow-panel light-iris panel">
        {!result ? <Status kind="loading">Loading rings…</Status> : !result.ok ? (
          <Status kind="error" retry={retry}>{result.message}</Status>
        ) : !rows.length ? <Status>No rings match these filters.</Status> : (
          <Table label="Detected rings">
            <thead><tr>
              <th scope="col">Ring</th><th scope="col" className="numeric">Accounts</th>
              <th scope="col" className="numeric">Transfers</th><th scope="col" className="numeric">Maximum risk</th>
              <th scope="col">First transfer (UTC)</th><th scope="col">Last transfer (UTC)</th>
              <th scope="col">Matched pattern</th><th scope="col" className="numeric">Overlap</th>
            </tr></thead>
            <tbody>{rows.map((ring) => (
              <tr key={ring.ring_id}>
                <th scope="row"><RingLink id={ring.ring_id} /></th>
                <td className="numeric">{count(ring.n_accounts)}</td><td className="numeric">{count(ring.n_edges)}</td>
                <td className="numeric"><Risk value={ring.max_risk} /></td>
                <td><TableTimestamp value={ring.first_ts} /></td>
                <td><TableTimestamp value={ring.last_ts} /></td>
                <td>{ring.matched_type ?? <span className="muted">Unmatched</span>}</td>
                <td className="numeric">{percent(ring.overlap)}</td>
              </tr>
            ))}</tbody>
          </Table>
        )}
        <Pagination {...pagination} size={result?.ok ? rows.length : undefined} />
      </div>
    </>
  );
}
