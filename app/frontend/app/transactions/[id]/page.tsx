import type { Metadata } from "next";
import Link from "next/link";
import { CopyButton } from "../../../components/copy-button";
import { ServerError } from "../../../components/server-error";
import { TransactionFacts } from "../../../components/transaction-facts";
import { PageHeader, Status } from "../../../components/ui";
import { getApi } from "../../../lib/api";

export const metadata: Metadata = { title: "Transaction detail" };

export default async function TransactionPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const result = await getApi(`/transactions/${encodeURIComponent(id)}`);
  return (
    <>
      <PageHeader title={<>Transaction <span className="mono">{id}</span>{result.ok && <CopyButton value={id} kind="transaction" />}</>}>
        <Link href="/alerts">← Alerts</Link>
      </PageHeader>
      {!result.ok ? (
        result.status === 400 || result.status === 404 ? <Status>No transaction matches this ID.</Status>
          : <ServerError message={result.message} />
      ) : <section className="glow-panel light-coral panel" aria-labelledby="transfer-details">
        <h2 id="transfer-details">Transfer details</h2>
        <TransactionFacts transaction={result.data} />
      </section>}
    </>
  );
}
