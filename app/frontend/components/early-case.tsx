"use client";

import { useMemo, useState, type CSSProperties } from "react";
import { score, usd } from "../lib/early";
import { count, decimal, percent, timestamp } from "../lib/format";
import type { CaseRecord, EarlyRingDetail } from "../lib/types";
import { CasePanel } from "./case-panel";
import { CopyButton } from "./copy-button";
import { CaseStatusPill } from "./early-common";
import { TransferGraph, type GraphEdge, type GraphNode } from "./transfer-graph";
import { AccountLink, Table } from "./ui";

const chartWidth = 600;
const chartHeight = 150;
const pad = { left: 34, right: 10, top: 12, bottom: 8 };

function GrowthChart({ detail }: { detail: EarlyRingDetail }) {
  const { growth, ring } = detail;
  const first = growth[0].ts;
  const span = Math.max(1, growth[growth.length - 1].ts - first);
  const peak = growth[growth.length - 1].accounts;
  const x = (ts: number) => pad.left + (ts - first) / span * (chartWidth - pad.left - pad.right);
  const y = (accounts: number) => chartHeight - pad.bottom - accounts / peak * (chartHeight - pad.top - pad.bottom);
  const path = growth.map((point, index) => index === 0
    ? `M ${x(point.ts)} ${y(point.accounts)}`
    : `H ${x(point.ts)} V ${y(point.accounts)}`).join(" ");
  const alertX = x(Math.min(Math.max(ring.first_alert_ts, first), first + span));
  const atAlert = growth.filter((point) => point.ts <= ring.first_alert_ts).at(-1) ?? growth[0];
  return (
    <figure className="growth">
      <svg viewBox={`0 0 ${chartWidth} ${chartHeight}`} role="img"
        aria-label={`Accounts involved over time, growing from ${count(growth[0].accounts)} to ${count(peak)}. The first alert came when ${count(atAlert.accounts)} accounts were involved.`}>
        <line className="growth-axis" x1={pad.left} x2={chartWidth - pad.right} y1={y(0)} y2={y(0)} />
        <text className="growth-tick" x={pad.left - 6} y={y(peak) + 4} textAnchor="end">{count(peak)}</text>
        <text className="growth-tick" x={pad.left - 6} y={y(0)} textAnchor="end">0</text>
        <path className="growth-line" d={path} />
        <line className="growth-alert" x1={alertX} x2={alertX} y1={pad.top - 6} y2={y(0)} />
        <circle className="growth-dot" cx={alertX} cy={y(atAlert.accounts)} r={4} />
        <text className="growth-tick" x={alertX + 6} y={pad.top}>First alert</text>
      </svg>
      <figcaption>
        <span className="mono">{timestamp(first)}</span> to <span className="mono">{timestamp(first + span)}</span> UTC.
        {" "}Accounts involved at the first alert: <strong>{count(atAlert.accounts)}</strong> of {count(peak)}.
        {" "}USD moved by then: <strong>{usd(atAlert.usd)}</strong> of {usd(growth[growth.length - 1].usd)}.
      </figcaption>
    </figure>
  );
}

function graphData({ accounts, edges }: EarlyRingDetail) {
  const risk = new Map<string, number>();
  for (const edge of edges) {
    for (const account of [edge.from, edge.to]) risk.set(account, Math.max(risk.get(account) ?? 0, edge.prob));
  }
  const nodes: GraphNode[] = accounts.map(({ acct_key }) => ({
    id: acct_key, bank: acct_key.split(":")[0], risk: risk.get(acct_key) ?? null, label_touch: null,
  }));
  const graphEdges: GraphEdge[] = edges.map((edge) => ({
    id: edge.edge_id, source: edge.from, target: edge.to, amount: edge.usd, ts: edge.ts,
    prob: edge.prob, is_laundering: null, currency: "USD",
  }));
  return { nodes, edges: graphEdges };
}

export function EarlyCase({ detail }: { detail: EarlyRingDetail }) {
  const { ring, reasons, watchlist } = detail;
  const [record, setRecord] = useState<CaseRecord>(detail.case);
  const graph = useMemo(() => graphData(detail), [detail]);
  const strongest = Math.max(...reasons.map((reason) => Math.abs(reason.mean_contribution)), Number.EPSILON);
  return (
    <>
      <dl className="glow-panel light-iris panel inline-facts overview-facts">
        <div><dt>Case status</dt><dd><CaseStatusPill status={record.status} /></dd></div>
        <div><dt>First alert (UTC)</dt><dd className="mono">{timestamp(ring.first_alert_ts)}</dd></div>
        <div><dt>Accounts</dt><dd className="mono">{count(ring.n_accounts)}</dd></div>
        <div><dt>Transfers</dt><dd className="mono">{count(ring.n_edges)}</dd></div>
        <div><dt>USD moved</dt><dd className="mono">{usd(ring.usd)}</dd></div>
        <div><dt>Matched pattern</dt><dd>{ring.matched_type ?? "Unmatched"}</dd></div>
        {ring.overlap !== null && <div><dt>Overlap</dt><dd className="mono">{percent(ring.overlap)}</dd></div>}
      </dl>
      <section className="glow-panel light-emerald panel" aria-labelledby="case-growth">
        <h2 id="case-growth">Growth</h2>
        <GrowthChart detail={detail} />
      </section>
      <section className="glow-panel light-iris panel" aria-labelledby="case-graph">
        <h2 id="case-graph">Transfer network</h2>
        <TransferGraph
          nodes={graph.nodes}
          edges={graph.edges}
          label={`Directed transfer graph for early ring ${ring.ring_id}`}
          summary={`${count(graph.nodes.length)} accounts and ${count(graph.edges.length)} directed transfers. Edge colour shows the highest alert probability between each pair.`}
        />
      </section>
      <section className="glow-panel light-ember panel" aria-labelledby="case-reasons">
        <h2 id="case-reasons">Why it was flagged</h2>
        <p className="section-note">The features that pushed the model&apos;s score up the most across this ring&apos;s transfers.</p>
        <Table label="Top reasons">
          <thead><tr>
            <th scope="col">Feature</th><th scope="col" className="numeric">Mean value</th>
            <th scope="col">Contribution</th><th scope="col" className="numeric">Transfers citing it</th>
          </tr></thead>
          <tbody>{reasons.map((reason) => (
            <tr key={reason.feature}>
              <th scope="row">{reason.label}</th>
              <td className="numeric">{reason.mean_value === null ? "–" : decimal(reason.mean_value)}</td>
              <td>
                <span className="contrib mono" style={{ "--fill": Math.abs(reason.mean_contribution) / strongest } as CSSProperties}>
                  <i aria-hidden="true" />{decimal(reason.mean_contribution)}
                </span>
              </td>
              <td className="numeric">{count(reason.n_edges)} of {count(ring.n_edges)}</td>
            </tr>
          ))}</tbody>
        </Table>
      </section>
      <section className="glow-panel light-cobalt panel" aria-labelledby="case-watchlist">
        <h2 id="case-watchlist">Watchlist</h2>
        <p className="section-note">Accounts closely linked to this ring that have not been alerted.</p>
        {watchlist.length ? (
          <Table label="Watchlist">
            <thead><tr>
              <th scope="col">Account</th><th scope="col" className="numeric">Score</th><th scope="col" className="numeric">Links to the ring</th>
            </tr></thead>
            <tbody>{watchlist.map((account) => (
              <tr key={account.acct_key}>
                <th scope="row">
                  {account.has_profile === false ? <>
                    <span className="mono">{account.acct_key}</span><CopyButton value={account.acct_key} kind="account" />
                    <span className="row-note muted">Account profile unavailable</span>
                  </> : <AccountLink id={account.acct_key} copy />}
                </th>
                <td className="numeric">{score(account.score)}</td><td className="numeric">{count(account.links)}</td>
              </tr>
            ))}</tbody>
          </Table>
        ) : <p className="muted">No linked accounts are on the watchlist.</p>}
      </section>
      <section className="glow-panel light-coral panel" aria-labelledby="case-narrative">
        <div className="section-heading">
          <h2 id="case-narrative">Draft narrative</h2>
          <span className="badge">Draft, review before filing</span>
        </div>
        <p className="narrative">{detail.narrative}<CopyButton value={detail.narrative} kind="narrative" /></p>
      </section>
      <section className="glow-panel light-emerald panel" aria-labelledby="case-actions">
        <h2 id="case-actions">Case</h2>
        <CasePanel record={record} onChange={setRecord} />
      </section>
    </>
  );
}
