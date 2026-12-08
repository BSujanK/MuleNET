import type { Metadata } from "next";
import { AlertTable } from "../../components/alert-table";
import { ServerError } from "../../components/server-error";
import { PageHeader, Status } from "../../components/ui";
import { getApi } from "../../lib/api";

export const metadata: Metadata = { title: "Alerts" };

export default async function Alerts() {
  const result = await getApi("/metrics");
  return (
    <>
      <PageHeader title="Alerts">Review flagged transfers and compare model scores on individual transactions.</PageHeader>
      {!result.ok ? <ServerError message={result.message} /> : Object.keys(result.data.models).length ? (
        <AlertTable models={Object.keys(result.data.models)} defaultModel={result.data.default_model} formats={result.data.pay_formats} />
      ) : <Status>No model scores are available.</Status>}
    </>
  );
}
