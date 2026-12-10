import type { Metadata } from "next";
import Link from "next/link";
import { ServerError } from "../../../components/server-error";
import { RingNetwork } from "../../../components/ring-network";
import { PageHeader, Risk, Status } from "../../../components/ui";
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
      <RingNetwork
        ringId={ring.ring_id}
        nodes={nodes}
        edges={edges}
        summary={`Showing ${count(nodes.length)}${detail.truncated ? ` of ${count(detail.n_nodes_total)}` : ""} accounts and ${count(edges.length)} directed transfers. ${count(knownCount)} shown transfers have a known laundering label.`}
      />
    </>
  );
}
