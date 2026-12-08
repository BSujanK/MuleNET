import type { Metadata } from "next";
import Link from "next/link";
import { ServerError } from "../../../components/server-error";
import { TransferGraph } from "../../../components/transfer-graph";
import { AccountLink, Label, PageHeader, RingLink, Risk, Status, Table } from "../../../components/ui";
import { getApi } from "../../../lib/api";
import { egoGraph } from "../../../lib/ego";
import { count, decimal, modelName, percent, timestamp } from "../../../lib/format";
import type { AccountDetail } from "../../../lib/types";

export const metadata: Metadata = { title: "Account detail" };

export default async function AccountPage({ params }: { params: Promise<{ acct: string }> }) {
  const { acct: segment } = await params;
  const acct = decodeURIComponent(segment);
  const [result, metrics] = await Promise.all([
    getApi(`/accounts/${encodeURIComponent(acct)}`), getApi("/metrics"),
  ]);
  return (
    <>
      <div className="breadcrumb"><Link href="/accounts">← Accounts</Link></div>
      <PageHeader title={<>Account <span className="mono">{acct}</span></>} />
      {!result.ok ? (
        result.status === 404 ? <Status>No account matches this ID.</Status> : <ServerError message={result.message} />
      ) : !metrics.ok ? <ServerError message={metrics.message} /> : (
        <>
          <dl className="inline-facts overview-facts">
            <div><dt>Maximum risk</dt><dd><Risk value={result.data.account.risk_max} /></dd></div>
            <div><dt>Mean risk</dt><dd className="mono">{percent(result.data.account.risk_mean)}</dd></div>
            <div><dt>Incoming</dt><dd className="mono">{count(result.data.account.n_in)}</dd></div>
            <div><dt>Outgoing</dt><dd className="mono">{count(result.data.account.n_out)}</dd></div>
            <div><dt>Flagged transfers</dt><dd className="mono">{count(result.data.account.n_flagged)}</dd></div>
            <div><dt>Alert</dt><dd>{result.data.account.alerted_1pct ? "Top 1%" : "None"}</dd></div>
            <div><dt>Detected ring</dt><dd>{result.data.ring ? <RingLink id={result.data.ring.ring_id} /> : "None"}</dd></div>
          </dl>
          <AccountNetwork detail={result.data} model={metrics.data.default_model} />
        </>
      )}
    </>
  );
}

function AccountNetwork({ detail, model }: { detail: AccountDetail; model: string }) {
  const graph = egoGraph(detail, model);
  return (
    <>
      <section aria-labelledby="neighbours">
        <h2 id="neighbours">Immediate network</h2>
        {detail.edges.length ? (
          <TransferGraph
            {...graph}
            center={detail.account.acct_key}
            label={`Directed transfers around account ${detail.account.acct_key}`}
            summary={`Showing ${count(graph.edges.length)} of ${count(detail.edges.length)} transfers between ${count(graph.nodes.length)} accounts, prioritised by ${modelName(model)} probability and recency. Counterparty size reflects its highest displayed score.`}
          />
        ) : <Status>No transfers are linked to this account.</Status>}
      </section>
      <section aria-labelledby="transfers">
        <h2 id="transfers">Account transfers</h2>
        <p className="section-note">The probability column uses {modelName(model)}. Expand a scored transfer to see all model scores.</p>
        {detail.edges.length ? (
          <Table label="Account transfers">
            <thead><tr>
              <th scope="col">Transaction</th><th scope="col">Time (UTC)</th>
              <th scope="col">From</th><th scope="col">To</th><th scope="col" className="numeric">Amount paid</th>
              <th scope="col">Label</th><th scope="col" className="numeric">Probability</th>
            </tr></thead>
            <tbody>{detail.edges.map((edge) => {
              const from = `${edge.from_bank}:${edge.from_acct}`;
              const to = `${edge.to_bank}:${edge.to_acct}`;
              const main = edge.scores.find((score) => score.model === model);
              return (
                <tr key={edge.edge_id}>
                  <th scope="row" className="mono">{edge.edge_id}</th>
                  <td className="mono nowrap">{timestamp(edge.ts)}</td>
                  <td>{from === detail.account.acct_key ? <span className="mono">{from}</span> : <AccountLink id={from} />}</td>
                  <td>{to === detail.account.acct_key ? <span className="mono">{to}</span> : <AccountLink id={to} />}</td>
                  <td className="numeric nowrap">{decimal(edge.amount_paid)} <span className="unit">{edge.pay_cur}</span></td>
                  <td><Label value={edge.is_laundering} /></td>
                  <td className="numeric">
                    {edge.scores.length ? (
                      <details className="row-scores">
                        <summary aria-label={`Model scores for transaction ${edge.edge_id}`}><Risk value={main?.prob ?? null} /></summary>
                        <dl>{edge.scores.map((score) => (
                          <div key={score.model}><dt>{modelName(score.model)}</dt><dd>{percent(score.prob)}</dd></div>
                        ))}</dl>
                      </details>
                    ) : <span className="muted">—</span>}
                  </td>
                </tr>
              );
            })}</tbody>
          </Table>
        ) : <Status>No transfer records are available.</Status>}
      </section>
    </>
  );
}
