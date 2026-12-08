import type { Metadata } from "next";
import Link from "next/link";
import { ServerError } from "../../../components/server-error";
import { CopyButton } from "../../../components/copy-button";
import { TransferGraph } from "../../../components/transfer-graph";
import { AccountLink, Label, PageHeader, Risk, Status, Table, TableTimestamp } from "../../../components/ui";
import { getApi } from "../../../lib/api";
import { count, decimal, percent, timestamp } from "../../../lib/format";
import type { RingDetail } from "../../../lib/types";

export const metadata: Metadata = { title: "Ring explorer" };

export default async function RingPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const result = await getApi(`/rings/${encodeURIComponent(id)}`);
  return (
    <>
      <PageHeader title={<>Ring <span className="mono">{id}</span></>}>
        <Link href="/rings">← Rings</Link>
        {result.ok && <> · Active from <span className="mono">{timestamp(result.data.ring.first_ts)}</span> to <span className="mono">{timestamp(result.data.ring.last_ts)}</span> UTC.</>}
      </PageHeader>
      {!result.ok ? (
        result.status === 404 || result.status === 400
          ? <Status>No ring matches this ID.</Status>
          : <ServerError message={result.message} />
      ) : <RingExplorer detail={result.data} />}
    </>
  );
}

function RingExplorer({ detail }: { detail: RingDetail }) {
  const { ring, nodes, edges } = detail;
  const knownCount = edges.filter((edge) => edge.is_laundering).length;
  return (
    <>
      <dl className="glow-panel light-iris panel inline-facts overview-facts">
        <div><dt>Matched pattern</dt><dd>{ring.matched_type ?? "Unmatched"}</dd></div>
        <div><dt>Overlap</dt><dd className="mono">{percent(ring.overlap)}</dd></div>
        <div><dt>Account count</dt><dd className="mono">{count(ring.n_accounts)}</dd></div>
        <div><dt>Transfer count</dt><dd className="mono">{count(ring.n_edges)}</dd></div>
        <div><dt>Maximum risk</dt><dd><Risk value={ring.max_risk} /></dd></div>
        {ring.total_amount_usd !== null && <div><dt>Total amount (USD)</dt><dd className="mono">{decimal(ring.total_amount_usd)}</dd></div>}
      </dl>
      <section className="glow-panel light-iris panel" aria-labelledby="ring-graph">
        <h2 id="ring-graph">Transfer network</h2>
        <TransferGraph
          nodes={nodes}
          edges={edges}
          label={`Directed transfer graph for ring ${ring.ring_id}`}
          summary={`Showing ${count(nodes.length)}${detail.truncated ? ` of ${count(detail.n_nodes_total)}` : ""} accounts and ${count(edges.length)} directed transfers. ${count(knownCount)} shown transfers have a known laundering label.`}
        />
      </section>
      <section className="glow-panel light-iris panel" aria-labelledby="records">
        <h2 id="records">Network records</h2>
        <details className="records">
          <summary>Accounts <span className="mono">({count(nodes.length)})</span></summary>
          {nodes.length ? (
            <Table label="Ring accounts">
              <thead><tr><th scope="col">Account</th><th scope="col">Bank</th><th scope="col" className="numeric">Risk</th><th scope="col">Touches known laundering</th></tr></thead>
              <tbody>{nodes.map((node) => (
                <tr key={node.id}>
                  <th scope="row"><AccountLink id={node.id} copy /></th><td className="mono">{node.bank}</td>
                  <td className="numeric"><Risk value={node.risk} /></td><td>{node.label_touch ? "Yes" : "No"}</td>
                </tr>
              ))}</tbody>
            </Table>
          ) : <Status>No accounts are available in this graph.</Status>}
        </details>
        <details className="records">
          <summary>Transfers <span className="mono">({count(edges.length)})</span></summary>
          {edges.length ? (
            <Table label="Ring transfers">
              <thead><tr>
                <th scope="col">Transaction</th><th scope="col">Time (UTC)</th><th scope="col">From</th><th scope="col">To</th>
                <th scope="col" className="numeric">Paid amount</th><th scope="col" className="numeric">Probability</th><th scope="col">Label</th>
              </tr></thead>
              <tbody>{edges.map((edge) => (
                <tr key={edge.id}>
                  <th scope="row" className="mono"><Link href={`/transactions/${edge.id}`}>{edge.id}</Link><CopyButton value={edge.id} kind="transaction" /></th><td><TableTimestamp value={edge.ts} /></td>
                  <td><AccountLink id={edge.source} copy /></td><td><AccountLink id={edge.target} copy /></td>
                  <td className="numeric">{decimal(edge.amount)}</td><td className="numeric"><Risk value={edge.prob} /></td>
                  <td><Label value={edge.is_laundering} /></td>
                </tr>
              ))}</tbody>
            </Table>
          ) : <Status>No transfers are available in this graph.</Status>}
        </details>
      </section>
    </>
  );
}
