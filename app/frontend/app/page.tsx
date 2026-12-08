import { OverviewPanels } from "../components/overview";
import { ServerError } from "../components/server-error";
import { PageHeader, Status } from "../components/ui";
import { getMetrics } from "../lib/metrics";
import { getOverview } from "../lib/overview-api";

export default async function Overview() {
  const result = await getMetrics();
  return (
    <>
      <PageHeader title="Overview" />
      {!result.ok ? <ServerError message={result.message} /> : !result.data.models[result.data.default_model] ? (
        <Status>No model metrics are available.</Status>
      ) : (
        <OverviewPanels metrics={result.data} initial={await getOverview(result.data.default_model)} />
      )}
    </>
  );
}
