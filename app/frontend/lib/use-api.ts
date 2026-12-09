"use client";

import { useEffect, useState } from "react";
import { getApi, type ApiResult, type Endpoint } from "./api";

export function useApi<T extends Endpoint>(endpoint: T, query = "") {
  const [attempt, setAttempt] = useState(0);
  const [loaded, setLoaded] = useState<{ key: string; result: ApiResult<T> }>();
  const key = JSON.stringify([endpoint, query, attempt]);

  useEffect(() => {
    const controller = new AbortController();
    void getApi(endpoint, query, controller.signal).then((result) => {
      if (!controller.signal.aborted) setLoaded({ key, result });
    });
    return () => controller.abort();
  }, [endpoint, query, key]);

  return {
    result: loaded?.key === key ? loaded.result : undefined,
    retry: () => setAttempt((previous) => previous + 1),
  };
}

export function useCursorList<T extends "/transactions" | "/accounts" | "/rings" | "/early/rings">(
  endpoint: T, initialFilters: Record<string, string>,
) {
  const [filters, setFilters] = useState(initialFilters);
  const [cursors, setCursors] = useState<string[]>([]);
  const query = new URLSearchParams({ ...filters, limit: "20" });
  if (cursors.length) query.set("cursor", cursors[cursors.length - 1]);
  const resource = useApi(endpoint, query.toString());
  const nextCursor = resource.result?.ok ? resource.result.data.next_cursor : null;

  return {
    ...resource,
    filters,
    updateFilters(nextFilters: Record<string, string>) {
      const nextQuery = new URLSearchParams({ ...nextFilters, limit: "20" });
      if (nextQuery.toString() === query.toString()) resource.retry();
      setCursors([]);
      setFilters(nextFilters);
    },
    pagination: {
      page: cursors.length + 1,
      previous: () => setCursors((previous) => previous.slice(0, -1)),
      hasNext: Boolean(nextCursor),
      next: () => {
        if (nextCursor) setCursors((previous) => [...previous, nextCursor]);
      },
    },
  };
}
