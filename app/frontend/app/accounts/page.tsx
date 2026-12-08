import type { Metadata } from "next";
import { AccountTable } from "../../components/account-table";
import { ServerError } from "../../components/server-error";
import { PageHeader } from "../../components/ui";
import { getApi } from "../../lib/api";
import { modelName } from "../../lib/format";

export const metadata: Metadata = { title: "Accounts" };

export default async function Accounts() {
  const result = await getApi("/metrics");
  return (
    <>
      <PageHeader title="Accounts">
        {result.ok ? <>Ranked by risk from <strong>{modelName(result.data.default_model)}</strong>.</> : "Review account risk and flagged activity."}
      </PageHeader>
      {result.ok ? <AccountTable /> : <ServerError message={result.message} />}
    </>
  );
}
