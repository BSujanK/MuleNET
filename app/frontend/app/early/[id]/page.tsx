import type { Metadata } from "next";
import Link from "next/link";
import { EarlyUnavailable } from "../../../components/early-common";
import { EarlyCase } from "../../../components/early-case";
import { ServerError } from "../../../components/server-error";
import { PageHeader, Status } from "../../../components/ui";
import { getApi } from "../../../lib/api";
import { isEarlyUnavailable } from "../../../lib/early";

export const metadata: Metadata = { title: "Early-warning case" };

export default async function EarlyCasePage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const result = await getApi(`/early/rings/${encodeURIComponent(id)}`);
  return (
    <>
      <PageHeader title={<>Ring <span className="mono">{id}</span></>}>
        <Link href="/cases">← Cases</Link>
      </PageHeader>
      {result.ok ? <EarlyCase detail={result.data} /> : isEarlyUnavailable(result) ? <EarlyUnavailable /> : (
        result.status === 404 || result.status === 400
          ? <Status>No early ring matches this ID.</Status>
          : <ServerError message={result.message} />
      )}
    </>
  );
}
