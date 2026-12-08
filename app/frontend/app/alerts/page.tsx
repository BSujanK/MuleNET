import type { Metadata } from "next";
import { AlertTable } from "../../components/alert-table";
import { ServerError } from "../../components/server-error";
import { PageHeader, Status } from "../../components/ui";
import { modelName } from "../../lib/format";
import { getMetrics } from "../../lib/metrics";

export const metadata: Metadata = { title: "Alerts" };

export default async function Alerts() {
  const result = await getMetrics();
  return (
    <>
      <PageHeader title="Alerts">
        {result.ok ? <>Flagged transfers · Default model <strong>{modelName(result.data.default_model)}</strong></> : "Flagged transfers and individual model scores."}
      </PageHeader>
      {!result.ok ? <ServerError message={result.message} /> : Object.keys(result.data.models).length ? (
        <AlertTable models={Object.keys(result.data.models)} defaultModel={result.data.default_model} formats={result.data.pay_formats} />
      ) : <Status>No model scores are available.</Status>}
    </>
  );
}
