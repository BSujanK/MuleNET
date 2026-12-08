import type { Metadata } from "next";
import { RingTable } from "../../components/ring-table";
import { ServerError } from "../../components/server-error";
import { PageHeader } from "../../components/ui";
import { modelName } from "../../lib/format";
import { getMetrics } from "../../lib/metrics";

export const metadata: Metadata = { title: "Rings" };

export default async function Rings() {
  const result = await getMetrics();
  return result.ok ? <RingTable model={modelName(result.data.default_model)} /> : (
    <>
      <PageHeader title="Rings">Review detected account groups and pattern matches.</PageHeader>
      <ServerError message={result.message} />
    </>
  );
}
