import { cache } from "react";
import { getApi } from "./api";

export const getMetrics = cache(() => getApi("/metrics"));
