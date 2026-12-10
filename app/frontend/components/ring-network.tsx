"use client";

import Link from "next/link";
import { useMemo, useState, type CSSProperties } from "react";
import { count, decimal, timestamp } from "../lib/format";
import type { RingEdge, RingNode } from "../lib/types";
import { CopyButton } from "./copy-button";
import { RingGraph } from "./ring-graph";
import { edgeRgb, ROLES, roles } from "./transfer-graph";
import { Risk, Status } from "./ui";

const tint = (rgb: [number, number, number]) => ({ "--tint": rgb.join(" ") }) as CSSProperties;

type Flow = { n_in: number; n_out: number; usd_in: number; usd_out: number };

export function RingNetwork({
  ringId, nodes, edges, summary,
}: { ringId: number; nodes: RingNode[]; edges: RingEdge[]; summary: string }) {
  const [selected, setSelected] = useState<string | null>(null);

  const flows = useMemo(() => {
    const totals = new Map<string, Flow>(nodes.map((node) => [node.id, { n_in: 0, n_out: 0, usd_in: 0, usd_out: 0 }]));
    for (const edge of edges) {
      const out = totals.get(edge.source);
      const into = totals.get(edge.target);
      if (out) { out.n_out += 1; out.usd_out += edge.amount; }
      if (into) { into.n_in += 1; into.usd_in += edge.amount; }
    }
    return totals;
  }, [nodes, edges]);
  const role = useMemo(() => roles(nodes, edges), [nodes, edges]);
  const accounts = useMemo(() => [...nodes].sort((a, b) => b.risk - a.risk || a.id.localeCompare(b.id)), [nodes]);
  const ordered = useMemo(() => [...edges].sort((a, b) => a.ts - b.ts || a.id - b.id), [edges]);
  const transfers = selected ? ordered.filter((edge) => edge.source === selected || edge.target === selected) : ordered;

  return (
    <>
      <section className="glow-panel light-iris panel" aria-labelledby="ring-graph">
        <h2 id="ring-graph">Transfer network</h2>
        <RingGraph
          nodes={nodes}
          edges={edges}
          label={`Directed transfer graph for ring ${ringId}`}
          summary={summary}
          selected={selected}
          onSelect={setSelected}
        />
      </section>
      <section className="glow-panel light-iris panel" aria-labelledby="records">
        <h2 id="records">Network records</h2>
        <p className="section-note">Pick an account to see only its transfers. Picking a node in the graph does the same.</p>
        <div className="bipartite">
          <div className="record-column" aria-labelledby="record-accounts">
            <header className="record-head">
              <h3 id="record-accounts">Accounts <span className="mono">{count(accounts.length)}</span></h3>
              <span className="muted">Highest risk first</span>
            </header>
            {accounts.length ? (
              <ul className="record-list" aria-label="Ring accounts">
                {accounts.map((node) => {
                  const flow = flows.get(node.id)!;
                  const active = node.id === selected;
                  return (
                    <li key={node.id} className={`record-card account-card${active ? " active" : ""}`} style={tint(ROLES[role.get(node.id)!].rgb)}>
                      <button type="button" className="record-pick" aria-pressed={active} onClick={() => setSelected(active ? null : node.id)}>
                        <span className="mono record-title">{node.id}</span>
                        <span className="record-meta">{ROLES[role.get(node.id)!].label} · Bank <span className="mono">{node.bank}</span></span>
                      </button>
                      <Risk value={node.risk} />
                      <dl className="record-flow">
                        <div><dt>Sent</dt><dd className="mono">{count(flow.n_out)} · {decimal(flow.usd_out)}</dd></div>
                        <div><dt>Received</dt><dd className="mono">{count(flow.n_in)} · {decimal(flow.usd_in)}</dd></div>
                      </dl>
                      <div className="record-foot">
                        {node.label_touch ? <span className="known">Touches known laundering</span> : <span className="muted">No known laundering</span>}
                        <span className="record-links">
                          <Link href={`/accounts/${encodeURIComponent(node.id)}`}>Account page</Link>
                          <CopyButton value={node.id} kind="account" />
                        </span>
                      </div>
                    </li>
                  );
                })}
              </ul>
            ) : <Status>No accounts are available in this graph.</Status>}
          </div>
          <div className="record-column" aria-labelledby="record-transfers">
            <header className="record-head">
              <h3 id="record-transfers">Transfers <span className="mono">{count(transfers.length)}</span></h3>
              {selected ? (
                <span className="record-filter">
                  <span className="muted">Of <span className="mono">{selected}</span></span>
                  <button type="button" onClick={() => setSelected(null)}>Show all</button>
                </span>
              ) : <span className="muted">Oldest first</span>}
            </header>
            {transfers.length ? (
              <ul className="record-list" aria-label="Ring transfers" aria-live="polite">
                {transfers.map((edge) => {
                  const direction = selected ? (edge.source === selected ? "Sent" : "Received") : null;
                  return (
                    <li key={edge.id} className={`record-card transfer-card${edge.is_laundering ? " laundering" : ""}`} style={tint(edgeRgb(edge.prob))}>
                      <div className="record-top">
                        <span className="record-title mono">
                          <Link href={`/transactions/${edge.id}`}>{edge.id}</Link>
                          <CopyButton value={edge.id} kind="transaction" />
                        </span>
                        <span className="record-meta mono">{timestamp(edge.ts)} UTC</span>
                      </div>
                      <p className="record-route">
                        {direction && <span className={`record-direction ${direction.toLowerCase()}`}>{direction}</span>}
                        <Link className="mono" href={`/accounts/${encodeURIComponent(edge.source)}`}>{edge.source}</Link>
                        <span className="record-arrow" aria-label="to">→</span>
                        <Link className="mono" href={`/accounts/${encodeURIComponent(edge.target)}`}>{edge.target}</Link>
                      </p>
                      <div className="record-foot">
                        <span className="record-amount">Paid <span className="mono">{decimal(edge.amount)}</span></span>
                        <Risk value={edge.prob} />
                        {edge.is_laundering ? <span className="known">Known laundering</span> : <span className="muted">Legitimate</span>}
                      </div>
                    </li>
                  );
                })}
              </ul>
            ) : <Status>No transfers are available in this graph.</Status>}
          </div>
        </div>
      </section>
    </>
  );
}
