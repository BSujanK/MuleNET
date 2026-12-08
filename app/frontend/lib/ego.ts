import type { AccountDetail } from "./types";
import type { GraphEdge, GraphNode } from "../components/transfer-graph";

const MAX_ACCOUNTS = 12;
const MAX_TRANSFERS = 24;

export function egoGraph({ account, edges }: AccountDetail, model: string) {
  const transfers = edges.map((edge) => ({
    id: edge.edge_id,
    ts: edge.ts,
    amount: edge.amount_paid,
    currency: edge.pay_cur,
    source: `${edge.from_bank}:${edge.from_acct}`,
    target: `${edge.to_bank}:${edge.to_acct}`,
    is_laundering: edge.is_laundering,
    prob: edge.scores.find((score) => score.model === model)?.prob ?? null,
  })).sort((a, b) => (b.prob ?? -1) - (a.prob ?? -1) || b.ts - a.ts || a.id - b.id);

  const center = account.acct_key;
  const nodes = new Map<string, GraphNode>([[center, {
    id: center, bank: center.split(":")[0], risk: account.risk_max, label_touch: account.label_touch,
  }]]);
  const chosen: GraphEdge[] = [];
  for (const edge of transfers) {
    if (chosen.length === MAX_TRANSFERS) break;
    const other = edge.source === center ? edge.target : edge.source;
    const node = nodes.get(other);
    if (!node && nodes.size >= MAX_ACCOUNTS) continue;
    if (!node) {
      nodes.set(other, {
        id: other, bank: other.split(":")[0], risk: edge.prob,
        label_touch: edge.is_laundering || null,
      });
    } else if (edge.is_laundering && other !== center) {
      node.label_touch = 1;
    }
    chosen.push(edge);
  }
  return { nodes: [...nodes.values()], edges: chosen };
}
