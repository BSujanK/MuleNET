import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { RingGraph } from "../components/ring-graph";
import type { RingEdge, RingNode } from "../lib/types";

const nodes: RingNode[] = [
  { id: "001:A", risk: 0.2, label_touch: 0, bank: "001" },
  { id: "001:B", risk: 0.9, label_touch: 1, bank: "001" },
  { id: "002:C", risk: 0.5, label_touch: 0, bank: "002" },
];
// Two transfers A -> B draw as one cable; C -> C is a transfer to itself and is not drawn.
const edges: RingEdge[] = [
  { id: 1, source: "001:A", target: "001:B", amount: 100, ts: 1_662_681_600, prob: 0.9, is_laundering: 1 },
  { id: 2, source: "001:A", target: "001:B", amount: 50, ts: 1_662_685_200, prob: 0.4, is_laundering: 0 },
  { id: 3, source: "001:B", target: "002:C", amount: 200, ts: 1_662_688_800, prob: 0.7, is_laundering: 1 },
  { id: 4, source: "002:C", target: "002:C", amount: 20, ts: 1_662_690_000, prob: 0.1, is_laundering: 0 },
];

let reduce = false;
beforeEach(() => {
  reduce = false;
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  vi.stubGlobal("matchMedia", () => ({ matches: reduce, addEventListener() {}, removeEventListener() {} }));
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

test("draws one cable per sender and receiver and none for a transfer to itself", () => {
  const { container } = render(<RingGraph nodes={nodes} edges={edges} label="Ring" summary="3 accounts" />);
  expect(container.querySelectorAll(".ring-cable")).toHaveLength(2);
  expect(container.querySelectorAll(".ring-node")).toHaveLength(3);
});

test("picking an account reports it, and picking it again clears it", () => {
  const onSelect = vi.fn();
  const { container, rerender } = render(<RingGraph nodes={nodes} edges={edges} label="Ring" summary="" onSelect={onSelect} />);
  fireEvent.click(container.querySelectorAll(".ring-node")[1]);
  expect(onSelect).toHaveBeenLastCalledWith("001:B");

  rerender(<RingGraph nodes={nodes} edges={edges} label="Ring" summary="" selected="001:B" onSelect={onSelect} />);
  expect(container.querySelector(".ring-flood.on")).not.toBeNull();
  fireEvent.click(container.querySelectorAll(".ring-node")[1]);
  expect(onSelect).toHaveBeenLastCalledWith(null);
});

test("offers a pause for the moving light, except when reduced motion is asked for", () => {
  render(<RingGraph nodes={nodes} edges={edges} label="Ring" summary="" />);
  expect(screen.getByRole("button", { name: "Pause flow" })).toBeTruthy();
  cleanup();
  reduce = true;
  render(<RingGraph nodes={nodes} edges={edges} label="Ring" summary="" />);
  expect(screen.queryByRole("button", { name: "Pause flow" })).toBeNull();
});
