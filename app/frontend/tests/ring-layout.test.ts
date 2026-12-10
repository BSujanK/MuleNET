import { expect, test } from "vitest";
import { columns } from "../components/ring-layout";

// S1 and S2 only send, the loop A -> B -> C -> A passes money on, and R only receives.
const ids = ["S1", "S2", "A", "B", "C", "R"];
const links = [
  { source: "S1", target: "A" },
  { source: "S2", target: "B" },
  { source: "A", target: "B" },
  { source: "B", target: "C" },
  { source: "C", target: "A" },
  { source: "C", target: "R" },
  { source: "R", target: "R" },
];

test("puts senders left, accounts passing money on in the middle and receivers right", () => {
  const { positions, bands } = columns(ids, links, 2);
  const x = (id: string) => positions.get(id)!.x;
  for (const sender of ["S1", "S2"]) for (const middle of ["A", "B", "C"]) expect(x(sender)).toBeLessThan(x(middle));
  for (const middle of ["A", "B", "C"]) expect(x(middle)).toBeLessThan(x("R"));
  expect(bands.map((band) => [band.label, band.count])).toEqual([["Money enters", 2], ["Passes through", 3], ["Money leaves", 1]]);
});

test("reports the loop money goes round and ignores a transfer to itself", () => {
  const { loops } = columns(ids, links, 2);
  expect(loops.map((group) => [...group].sort())).toEqual([["A", "B", "C"]]);
});

test("runs the flow top to bottom in a frame taller than wide", () => {
  const { positions } = columns(ids, links, 0.5);
  expect(positions.get("S1")!.y).toBeLessThan(positions.get("A")!.y);
  expect(positions.get("A")!.y).toBeLessThan(positions.get("R")!.y);
});
