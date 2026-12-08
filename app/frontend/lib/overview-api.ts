import { getApi } from "./api";

export async function getOverview(model: string, signal?: AbortSignal) {
  const query = new URLSearchParams({ model }).toString();
  const [series, histogram, patterns, activity] = await Promise.all([
    getApi("/overview/series", query, signal),
    getApi("/overview/histogram", query, signal),
    getApi("/overview/patterns", query, signal),
    getApi("/activity", query, signal),
  ]);
  if (!series.ok) return series;
  if (!histogram.ok) return histogram;
  if (!patterns.ok) return patterns;
  if (!activity.ok) return activity;
  return {
    ok: true as const,
    data: { series: series.data, histogram: histogram.data, patterns: patterns.data, activity: activity.data },
  };
}

export type OverviewResult = Awaited<ReturnType<typeof getOverview>>;
