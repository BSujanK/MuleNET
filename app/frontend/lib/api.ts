import type {
  Account, AccountDetail, CaseEventRequest, CaseRecord, EarlyRing, EarlyRingDetail, EarlySummary, EarlyTimeline,
  Metrics, OverviewPatterns, OverviewSeries, Page, PatternOutcome, ProbabilityBin, Ring, RingDetail,
  ScoredTransaction, SearchMatch, TransactionDetail,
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
  "/early/summary": EarlySummary;
  "/early/patterns": PatternOutcome[];
  "/early/timeline": EarlyTimeline;
  "/early/rings": Page<EarlyRing>;
} & Record<`/transactions/${string}`, TransactionDetail>
  & Record<`/accounts/${string}`, AccountDetail>
  & Record<`/rings/${string}`, RingDetail>
  & Record<`/early/rings/${string}`, EarlyRingDetail>;

export type Endpoint = keyof Endpoints;
export type ApiFailure = { ok: false; status: number; code?: string; message: string };
export type ApiResult<T extends Endpoint> = { ok: true; data: Endpoints[T] } | ApiFailure;

async function request<D>(
  path: string, init: RequestInit, signal?: AbortSignal,
): Promise<{ ok: true; data: D } | ApiFailure> {
  const base = process.env.NEXT_PUBLIC_API_BASE || "http://127.0.0.1:8000";
  const timeout = AbortSignal.timeout(15_000);
  try {
    const response = await fetch(`${base.replace(/\/$/, "")}/api${path}`, {
      ...init,
      cache: "no-store",
      signal: signal ? AbortSignal.any([timeout, signal]) : timeout,
    });
    if (response.ok) return { ok: true, data: await response.json() };
    const body = await response.json().catch(() => null);
    return {
      ok: false,
      status: response.status,
      code: body?.error?.code,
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

export function getApi<T extends Endpoint>(
  endpoint: T, query = "", signal?: AbortSignal,
): Promise<ApiResult<T>> {
  return request<Endpoints[T]>(`${endpoint}${query ? `?${query}` : ""}`, {}, signal);
}

export function postApi(
  endpoint: `/cases/${string}/events`, body: CaseEventRequest, signal?: AbortSignal,
) {
  return request<CaseRecord>(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  }, signal);
}
