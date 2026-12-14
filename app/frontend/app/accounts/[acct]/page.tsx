import type { Metadata } from "next";
import Link from "next/link";
import { ServerError } from "../../../components/server-error";
import { CopyButton } from "../../../components/copy-button";
import { TransferGraph } from "../../../components/transfer-graph";
import { AccountLink, Label, PageHeader, RingLink, Risk, Status, Table, TableTimestamp } from "../../../components/ui";
import { getApi } from "../../../lib/api";
import { egoGraph } from "../../../lib/ego";
import { count, decimal, modelName, percent } from "../../../lib/format";
import { getMetrics } from "../../../lib/metrics";
import type { AccountDetail } from "../../../lib/types";

export const metadata: Metadata = { title: "Account detail" };
const TRANSFERS_PER_PAGE = 50;

export default async function AccountPage({ params, searchParams }: {
  params: Promise<{ acct: string }>;
  searchParams?: Promise<{ page?: string | string[] }>;
}) {
  const { acct: segment } = await params;
  const acct = decodeURIComponent(segment);
  const [result, metrics, query] = await Promise.all([
    getApi(`/accounts/${encodeURIComponent(acct)}`), getMetrics(), searchParams,
  ]);
  const page = typeof query?.page === "string" && /^\d+$/.test(query.page) ? Number(query.page) : 1;
  return (
    <>
      <PageHeader title={<>Account <span className="mono">{acct}</span>{result.ok && <CopyButton value={acct} kind="account" />}</>}>
        <Link href="/accounts">← Accounts</Link>
        {result.ok && metrics.ok && <> · Risk scored by <strong>{modelName(metrics.data.default_model)}</strong></>}
      </PageHeader>
      {!result.ok ? (
        result.status === 404 ? <Status>No account matches this ID.</Status> : <ServerError message={result.message} />
      ) : !metrics.ok ? <ServerError message={metrics.message} /> : (
        <>
          <dl className="glow-panel light-ember panel inline-facts overview-facts">
            <div><dt>Maximum risk</dt><dd><Risk value={result.data.account.risk_max} /></dd></div>
            <div><dt>Mean risk</dt><dd className="mono">{percent(result.data.account.risk_mean)}</dd></div>
            <div><dt>Incoming</dt><dd className="mono">{count(result.data.account.n_in)}</dd></div>
            <div><dt>Outgoing</dt><dd className="mono">{count(result.data.account.n_out)}</dd></div>
            <div><dt>Flagged transfers</dt><dd className="mono">{count(result.data.account.n_flagged)}</dd></div>
            <div><dt>Alert</dt><dd>{result.data.account.alerted_1pct ? "Top 1%" : "None"}</dd></div>
            <div><dt>Detected ring</dt><dd>{result.data.ring ? <RingLink id={result.data.ring.ring_id} /> : "None"}</dd></div>
          </dl>
          <AccountNetwork detail={result.data} model={metrics.data.default_model} requestedPage={page} />
        </>
      )}
    </>
  );
}

function AccountNetwork({ detail, model, requestedPage }: { detail: AccountDetail; model: string; requestedPage: number }) {
  const graph = egoGraph(detail, model);
  const pages = Math.max(1, Math.ceil(detail.edges.length / TRANSFERS_PER_PAGE));
  const page = Math.min(pages, Math.max(1, requestedPage));
  const start = (page - 1) * TRANSFERS_PER_PAGE;
  const edges = detail.edges.slice(start, start + TRANSFERS_PER_PAGE);
  const accountPath = `/accounts/${encodeURIComponent(detail.account.acct_key)}`;
  const transferPage = (next: number) => `${accountPath}${next > 1 ? `?page=${next}` : ""}#transfers`;
  return (
    <>
      <section className="glow-panel light-iris panel" aria-labelledby="neighbours">
        <h2 id="neighbours">Immediate network</h2>
        {detail.edges.length ? (
          <TransferGraph
            {...graph}
            center={detail.account.acct_key}
            label={`Directed transfers around account ${detail.account.acct_key}`}
            summary={`Showing ${count(graph.edges.length)} of ${count(detail.edges.length)} transfers between ${count(graph.nodes.length)} accounts, prioritised by ${modelName(model)} probability and recency.`}
          />
        ) : <Status>No transfers are linked to this account.</Status>}
      </section>
      <section className="glow-panel light-ember panel" aria-labelledby="transfers">
        <h2 id="transfers">Account transfers</h2>
        <p className="section-note">The probability column uses {modelName(model)}. Expand a scored transfer to see all model scores.</p>
        {pages > 1 && (
          <nav className="pagination" aria-label="Account transfer pages">
            <span>Transfers <span className="mono">{count(start + 1)}–{count(start + edges.length)}</span> of <span className="mono">{count(detail.edges.length)}</span></span>
            <div className="button-group">
              {page > 1 && <Link href={transferPage(page - 1)} prefetch={false}>Previous</Link>}
              {page < pages && <Link href={transferPage(page + 1)} prefetch={false}>Next</Link>}
            </div>
          </nav>
        )}
        {edges.length ? (
          <Table label="Account transfers">
            <thead><tr>
              <th scope="col">Transaction</th><th scope="col">Time (UTC)</th>
              <th scope="col">From</th><th scope="col">To</th><th scope="col" className="numeric">Amount paid</th>
              <th scope="col">Label</th><th scope="col" className="numeric">Probability</th>
            </tr></thead>
            <tbody>{edges.map((edge) => {
              const from = `${edge.from_bank}:${edge.from_acct}`;
              const to = `${edge.to_bank}:${edge.to_acct}`;
              const main = edge.scores.find((score) => score.model === model);
              return (
                <tr key={edge.edge_id}>
                  <th scope="row" className="mono"><Link href={`/transactions/${edge.edge_id}`}>{edge.edge_id}</Link><CopyButton value={edge.edge_id} kind="transaction" /></th>
                  <td><TableTimestamp value={edge.ts} /></td>
                  <td>{from === detail.account.acct_key ? <><span className="mono">{from}</span><CopyButton value={from} kind="account" /></> : <AccountLink id={from} copy />}</td>
                  <td>{to === detail.account.acct_key ? <><span className="mono">{to}</span><CopyButton value={to} kind="account" /></> : <AccountLink id={to} copy />}</td>
                  <td className="numeric nowrap">{decimal(edge.amount_paid)} <span className="unit">{edge.pay_cur}</span></td>
                  <td><Label value={edge.is_laundering} /></td>
                  <td className="numeric">
                    {edge.scores.length ? (
                      <details className="row-scores">
                        <summary aria-label={`${main ? percent(main.prob) : "—"} · Model scores for transaction ${edge.edge_id}`}>
                          <Risk value={main?.prob ?? null} />
                        </summary>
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
