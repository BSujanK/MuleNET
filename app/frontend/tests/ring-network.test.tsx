import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, test, vi } from "vitest";
import { RingNetwork } from "../components/ring-network";
import type { RingEdge, RingNode } from "../lib/types";

vi.mock("../components/ring-graph", () => ({
  RingGraph: ({ nodes, onSelect }: { nodes: RingNode[]; onSelect?: (id: string | null) => void }) => (
    <div>{nodes.map((node) => <button key={node.id} type="button" onClick={() => onSelect?.(node.id)}>node {node.id}</button>)}</div>
  ),
}));

afterEach(cleanup);

const nodes: RingNode[] = [
  { id: "001:A", risk: 0.2, label_touch: 0, bank: "001" },
  { id: "001:B", risk: 0.9, label_touch: 1, bank: "001" },
  { id: "002:C", risk: 0.5, label_touch: 0, bank: "002" },
];
const edges: RingEdge[] = [
  { id: 30, source: "002:C", target: "001:A", amount: 300, ts: 1_662_690_000, prob: 0.4, is_laundering: 0 },
  { id: 10, source: "001:A", target: "001:B", amount: 100, ts: 1_662_681_600, prob: 0.9, is_laundering: 1 },
  { id: 20, source: "001:B", target: "002:C", amount: 200, ts: 1_662_685_200, prob: 0.7, is_laundering: 1 },
];

const transferIds = () =>
  within(screen.getByRole("list", { name: "Ring transfers" })).getAllByRole("listitem").map((item) => within(item).getAllByRole("link")[0].textContent);

test("lists accounts by risk and transfers by time, and picking an account keeps only its transfers", async () => {
  const user = userEvent.setup();
  render(<RingNetwork ringId={7} nodes={nodes} edges={edges} summary="3 accounts" />);

  const accounts = within(screen.getByRole("list", { name: "Ring accounts" })).getAllByRole("button", { pressed: false });
  expect(accounts.map((button) => button.textContent)).toEqual(["001:BPasses money on · Bank 001", "002:CPasses money on · Bank 002", "001:APasses money on · Bank 001"]);
  expect(transferIds()).toEqual(["10", "20", "30"]);

  await user.click(screen.getByRole("button", { name: /^001:A/ }));
  expect(screen.getByRole("button", { name: /^001:A/ })).toHaveProperty("ariaPressed", "true");
  expect(transferIds()).toEqual(["10", "30"]);
  const list = within(screen.getByRole("list", { name: "Ring transfers" }));
  expect(list.getAllByText(/^(Sent|Received)$/).map((tag) => tag.textContent)).toEqual(["Sent", "Received"]);

  await user.click(screen.getByRole("button", { name: "Show all" }));
  expect(transferIds()).toEqual(["10", "20", "30"]);
});

test("picking a node in the graph filters the transfers the same way", async () => {
  const user = userEvent.setup();
  render(<RingNetwork ringId={7} nodes={nodes} edges={edges} summary="3 accounts" />);

  await user.click(screen.getByRole("button", { name: "node 002:C" }));
  expect(transferIds()).toEqual(["20", "30"]);
  expect(screen.getByRole("button", { name: /^002:C/ })).toHaveProperty("ariaPressed", "true");
});

test("pages through transfers and returns to the first page when an account is selected", async () => {
  const user = userEvent.setup();
  const repeated = Array.from({ length: 10 }, (_, index) => ({ ...edges[1], id: index + 1 }));
  render(<RingNetwork ringId={7} nodes={nodes} edges={repeated} summary="3 accounts" />);

  const pager = within(screen.getByRole("navigation", { name: "Ring transfer pages" }));
  expect(transferIds()).toHaveLength(8);
  await user.click(pager.getByRole("button", { name: "Next" }));
  expect(transferIds()).toEqual(["9", "10"]);
  await user.click(screen.getByRole("button", { name: "node 001:A" }));
  expect(transferIds()).toEqual(["1", "2", "3", "4", "5", "6", "7", "8"]);
});
