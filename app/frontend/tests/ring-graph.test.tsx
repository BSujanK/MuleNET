import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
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
  vi.restoreAllMocks();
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

test("a touch scroll that cancels a background gesture keeps the picked account", () => {
  const onSelect = vi.fn();
  const { container } = render(<RingGraph nodes={nodes} edges={edges} label="Ring" summary="" selected="001:B" onSelect={onSelect} />);
  const ground = container.querySelector(".ring-ground")!;
  Object.defineProperty(ground, "setPointerCapture", { value: vi.fn() });
  fireEvent.pointerDown(ground, { pointerType: "touch", pointerId: 1 });
  fireEvent.pointerCancel(ground, { pointerType: "touch", pointerId: 1 });

  expect(onSelect).not.toHaveBeenCalled();
  fireEvent.pointerDown(ground, { pointerType: "touch", pointerId: 1 });
  fireEvent.pointerUp(ground, { pointerType: "touch", pointerId: 1 });
  expect(onSelect).toHaveBeenCalledWith(null);
});

test("lays out account details and moves the measured tooltip away from the bottom-right edge", () => {
  const { container } = render(<RingGraph nodes={nodes} edges={edges} label="Ring" summary="" onSelect={vi.fn()} />);
  const frame = container.querySelector(".ring-frame")!;
  Object.defineProperties(frame, { clientWidth: { value: 310 }, clientHeight: { value: 360 } });
  vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockReturnValue(220);
  vi.spyOn(HTMLElement.prototype, "offsetHeight", "get").mockReturnValue(240);

  fireEvent.pointerOver(container.querySelectorAll(".ring-node")[2], { clientX: 300, clientY: 350 });

  const tooltip = screen.getByRole("tooltip");
  expect(within(tooltip).getByText("002:C")).toBeTruthy();
  expect(within(tooltip).getByText("Receives only")).toBeTruthy();
  expect(within(tooltip).getByText("50.0%")).toBeTruthy();
  expect(within(tooltip).getByText("Transfers in ring")).toBeTruthy();
  expect(within(tooltip).getByText("1 · hidden in graph")).toBeTruthy();
  expect(tooltip.style.left).toBe("66px");
  expect(tooltip.style.top).toBe("96px");
});

test("shows the route, total paid, score and laundering count for a transfer pair", () => {
  const { container } = render(<RingGraph nodes={nodes} edges={edges} label="Ring" summary="" />);
  fireEvent.pointerOver(container.querySelector(".ring-hit")!);

  const tooltip = within(screen.getByRole("tooltip"));
  for (const value of ["2 transfers", "001:A", "001:B", "First transfer (UTC)", "Last transfer (UTC)", "150.00", "90.0%", "1 known laundering"]) {
    expect(tooltip.getByText(value)).toBeTruthy();
  }
});

test("keeps the account tooltip clear of the hovered node and its label", () => {
  const { container } = render(<RingGraph nodes={nodes} edges={edges} label="Ring" summary="" />);
  const frame = container.querySelector(".ring-frame")!;
  Object.defineProperties(frame, { clientWidth: { value: 310 }, clientHeight: { value: 360 } });
  vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockReturnValue(140);
  vi.spyOn(HTMLElement.prototype, "offsetHeight", "get").mockReturnValue(100);
  const node = container.querySelectorAll(".ring-node")[2];
  const nodeBox = new DOMRect(170, 160, 30, 34);
  const labelBox = new DOMRect(205, 163, 81, 24);
  vi.spyOn(node.querySelector(".ring-glass")!, "getBoundingClientRect").mockReturnValue(nodeBox);
  const label = [...container.querySelectorAll(".ring-label")].find((element) => element.textContent === "002:C")!;
  vi.spyOn(label, "getBoundingClientRect").mockReturnValue(labelBox);

  fireEvent.pointerOver(node, { clientX: 197, clientY: 168 });

  const card = screen.getByRole("tooltip");
  const x = Number.parseFloat(card.style.left);
  const y = Number.parseFloat(card.style.top);
  for (const box of [nodeBox, labelBox]) {
    expect(x + 140 <= box.left || x >= box.right || y + 100 <= box.top || y >= box.bottom).toBe(true);
  }
});

test("offers a pause for the moving light, except when reduced motion is asked for", () => {
  render(<RingGraph nodes={nodes} edges={edges} label="Ring" summary="" />);
  expect(screen.getByRole("button", { name: "Pause flow" })).toBeTruthy();
  cleanup();
  reduce = true;
  render(<RingGraph nodes={nodes} edges={edges} label="Ring" summary="" />);
  expect(screen.queryByRole("button", { name: "Pause flow" })).toBeNull();
});
