import { expect, test } from "vitest";
import { paidLine, roles, type GraphEdge } from "../components/transfer-graph";

const edge: GraphEdge = {
  id: 1, source: "001:A", target: "001:B", amount: 1250.5, ts: 1_662_681_600, prob: 0.9, is_laundering: null, currency: "USD",
};

test("shows the paid amount with its currency", () => {
  expect(paidLine(edge)).toBe("Paid 1,250.50 USD");
});

test("says there is no USD rate instead of formatting a null amount as zero", () => {
  expect(paidLine({ ...edge, amount: null })).toBe("Paid: no USD rate");
});

test("gives each account its role in the flow and ignores transfers to itself", () => {
  const ids = ["A", "B", "C", "D"].map((id) => ({ id }));
  const flow = [
    { source: "A", target: "B" },
    { source: "B", target: "C" },
    { source: "C", target: "C" },
    { source: "D", target: "D" },
  ];
  expect(Object.fromEntries(roles(ids, flow))).toEqual({ A: "source", B: "through", C: "sink", D: "through" });
});
