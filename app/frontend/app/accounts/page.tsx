import type { Metadata } from "next";
import { AccountTable } from "../../components/account-table";
import { ServerError } from "../../components/server-error";
import { PageHeader } from "../../components/ui";
import { modelName } from "../../lib/format";
import { getMetrics } from "../../lib/metrics";

export const metadata: Metadata = { title: "Accounts" };

export default async function Accounts() {
  const result = await getMetrics();
  return result.ok ? <AccountTable model={modelName(result.data.default_model)} /> : (
    <>
      <PageHeader title="Accounts">Review account risk and flagged activity.</PageHeader>
      <ServerError message={result.message} />
    </>
  );
}
