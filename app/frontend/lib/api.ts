import type {
  Account, AccountDetail, Metrics, OverviewPatterns, OverviewSeries, Page, ProbabilityBin, Ring,
  RingDetail, ScoredTransaction, SearchMatch, TransactionDetail,
} from "./types";

type Endpoints = {
  "/health": { status: "ok" };
  "/metrics": Metrics;
  "/transactions": Page<ScoredTransaction>;
  "/accounts": Page<Account>;
  "/rings": Page<Ring>;
  "/overview/series": OverviewSeries;
  "/overview/histogram": ProbabilityBin[];
  "/overview/patterns": OverviewPatterns;
  "/activity": ScoredTransaction[];
  "/search": SearchMatch[];
} & Record<`/transactions/${string}`, TransactionDetail>
  & Record<`/accounts/${string}`, AccountDetail>
  & Record<`/rings/${string}`, RingDetail>;

export type Endpoint = keyof Endpoints;
export type ApiResult<T extends Endpoint> =
  | { ok: true; data: Endpoints[T] }
  | { ok: false; status: number; message: string };

export async function getApi<T extends Endpoint>(
  endpoint: T, query = "", signal?: AbortSignal,
): Promise<ApiResult<T>> {
  const base = process.env.NEXT_PUBLIC_API_BASE || "http://127.0.0.1:8000";
  const timeout = AbortSignal.timeout(15_000);
  try {
    const response = await fetch(`${base.replace(/\/$/, "")}/api${endpoint}${query ? `?${query}` : ""}`, {
      cache: "no-store",
      signal: signal ? AbortSignal.any([timeout, signal]) : timeout,
    });
    if (response.ok) return { ok: true, data: await response.json() };
    const body = await response.json().catch(() => null);
    return {
      ok: false,
      status: response.status,
      message: body?.error?.message ?? `The API returned HTTP ${response.status}.`,
    };
  } catch {
    return {
      ok: false,
      status: 0,
      message: timeout.aborted ? "The API took too long to respond." : "The API is unreachable.",
    };
  }
}
