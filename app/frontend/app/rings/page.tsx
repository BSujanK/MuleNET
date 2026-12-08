import type { Metadata } from "next";
import { RingTable } from "../../components/ring-table";
import { ServerError } from "../../components/server-error";
import { PageHeader } from "../../components/ui";
import { getApi } from "../../lib/api";
import { modelName } from "../../lib/format";

export const metadata: Metadata = { title: "Rings" };

export default async function Rings() {
  const result = await getApi("/metrics");
  return (
    <>
      <PageHeader title="Rings">
        {result.ok ? <>Detected groups of accounts and transfers scored by <strong>{modelName(result.data.default_model)}</strong>.</> : "Review detected account groups and pattern matches."}
      </PageHeader>
      {result.ok ? <RingTable /> : <ServerError message={result.message} />}
    </>
  );
}
