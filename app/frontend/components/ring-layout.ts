export type Role = "source" | "through" | "sink";
type Link = { source: string; target: string };
type Point = { x: number; y: number };

/** An account's role among the shown transfers; transfers to itself do not count. */
export function roles(nodes: { id: string }[], edges: Link[]) {
  const sends = new Set<string>();
  const receives = new Set<string>();
  for (const edge of edges) {
    if (edge.source === edge.target) continue;
    sends.add(edge.source);
    receives.add(edge.target);
  }
  return new Map<string, Role>(nodes.map((node) => [
    node.id,
    sends.has(node.id) && !receives.has(node.id) ? "source" : receives.has(node.id) && !sends.has(node.id) ? "sink" : "through",
  ]));
}

/** Groups of accounts that money can go round: the strongly connected components, largest first. */
function loops(ids: string[], next: Map<string, string[]>) {
  const index = new Map<string, number>();
  const low = new Map<string, number>();
  const stack: string[] = [];
  const onStack = new Set<string>();
  const found: string[][] = [];
  const visit = (id: string) => {
    index.set(id, index.size);
    low.set(id, index.get(id)!);
    stack.push(id);
    onStack.add(id);
    for (const to of next.get(id) ?? []) {
      if (!index.has(to)) {
        visit(to);
        low.set(id, Math.min(low.get(id)!, low.get(to)!));
      } else if (onStack.has(to)) {
        low.set(id, Math.min(low.get(id)!, index.get(to)!));
      }
    }
    if (low.get(id) === index.get(id)) {
      const group: string[] = [];
      let member: string;
      do {
        member = stack.pop()!;
        onStack.delete(member);
        group.push(member);
      } while (member !== id);
      found.push(group.reverse());
    }
  };
  for (const id of ids) if (!index.has(id)) visit(id);
  return found;
}

export type Band = { label: string; count: number; at: Point };
export type Side = "top" | "bottom" | "left" | "right";
/** `crowded` holds senders and receivers in an inner column, where a label would run into the next column. */
export type Columns = { positions: Map<string, Point>; loops: string[][]; bands: Band[]; sides: Map<string, Side>; crowded: Set<string> };

const ROW = 26;
const SUB_GAP = 20;
/** Room around a loop for its box and its members' labels. */
const LOOP_MARGIN = 3.4 * ROW;
const BAND_GAP = 200;

type Unit = { members: string[]; size: number; order: number; layer: number };

/**
 * Lays a ring out as money flow: accounts that only send on the left, accounts that pass money on in the middle,
 * accounts that only receive on the right. Accounts that money goes round sit together on a small circle. Units
 * are ordered by the mean position of the accounts they trade with, which keeps crossing lines down. With
 * `aspect` is the frame's width over its height: the column height is chosen so the drawing comes closest to that
 * shape, and in a frame taller than wide the flow runs top to bottom instead.
 */
export function columns(ids: string[], links: Link[], aspect = 2): Columns {
  const across = aspect >= 1;
  const goal = Math.log(across ? aspect : 1 / aspect);
  const role = roles(ids.map((id) => ({ id })), links);
  const next = new Map<string, string[]>();
  const prev = new Map<string, string[]>();
  for (const { source, target } of links) {
    if (source === target) continue;
    next.set(source, [...(next.get(source) ?? []), target]);
    prev.set(target, [...(prev.get(target) ?? []), source]);
  }
  const of = (kind: Role) => ids.filter((id) => role.get(id) === kind);
  const through = of("through");
  const inside = new Set(through);
  const middleNext = new Map(through.map((id) => [id, (next.get(id) ?? []).filter((to) => inside.has(to))]));
  const groups = loops(through, middleNext);

  const busy = (id: string) => (next.get(id)?.length ?? 0) + (prev.get(id)?.length ?? 0);
  const gcd = (a: number, b: number): number => (b ? gcd(b, a % b) : a);
  // Around a loop the busiest accounts are spread out, so the labelled ones never sit side by side.
  const spread = (members: string[]) => {
    if (members.length < 4) return members;
    let stride = Math.floor(members.length / 2);
    while (gcd(stride, members.length) !== 1) stride -= 1;
    const slots: string[] = new Array(members.length);
    [...members].sort((a, b) => busy(b) - busy(a)).forEach((id, index) => { slots[(index * stride) % members.length] = id; });
    return slots;
  };
  const unit = (members: string[]): Unit => ({
    members: spread(members),
    size: members.length === 1 ? ROW : 2 * Math.max(ROW * 0.8, (members.length * ROW * 1.1) / (2 * Math.PI)) + LOOP_MARGIN,
    order: 0,
    layer: 0,
  });
  const senders = of("source").map((id) => unit([id]));
  const receivers = of("sink").map((id) => unit([id]));
  const middle = groups.map(unit);

  // Tarjan returns components in reverse topological order, so walking it backwards visits senders first.
  const home = new Map<string, Unit>();
  for (const group of middle) for (const id of group.members) home.set(id, group);
  for (const group of [...middle].reverse()) {
    for (const id of group.members) {
      for (const to of middleNext.get(id) ?? []) {
        const target = home.get(to)!;
        if (target !== group) target.layer = Math.max(target.layer, group.layer + 1);
      }
    }
  }

  const positions = new Map<string, Point>();
  let tallest = ROW;
  const spans: { start: number; end: number }[] = [];

  const pack = (units: Unit[], start: number) => {
    const total = units.reduce((sum, item) => sum + item.size, 0);
    const count = Math.max(1, Math.ceil(total / tallest));
    const target = total / count;
    const stacks: Unit[][] = [[]];
    let height = 0;
    for (const item of units) {
      const current = stacks[stacks.length - 1];
      if (current.length && height + item.size > target * 1.08 && stacks.length < count) {
        stacks.push([item]);
        height = item.size;
      } else {
        current.push(item);
        height += item.size;
      }
    }
    let u = start;
    for (const stack of stacks) {
      const width = Math.max(...stack.map((item) => item.size));
      const filled = stack.reduce((sum, item) => sum + item.size, 0);
      let v = -filled / 2;
      for (const item of stack) {
        const middleU = u + width / 2;
        const middleV = v + item.size / 2;
        if (item.members.length === 1) {
          positions.set(item.members[0], { x: middleU, y: middleV });
        } else {
          const radius = (item.size - LOOP_MARGIN) / 2;
          item.members.forEach((id, index) => {
            const angle = -Math.PI / 2 + (2 * Math.PI * index) / item.members.length;
            positions.set(id, { x: middleU + radius * Math.cos(angle), y: middleV + radius * Math.sin(angle) });
          });
        }
        v += item.size;
      }
      u += width + SUB_GAP;
    }
    return u - SUB_GAP;
  };

  const meanV = (members: string[]) => {
    const placed = members.map((id) => positions.get(id)?.y).filter((v): v is number => v !== undefined);
    return placed.length ? placed.reduce((sum, v) => sum + v, 0) / placed.length : 0;
  };
  const sortBy = (units: Unit[], neighbours: (id: string) => string[], byLayer = false) => {
    for (const item of units) item.order = meanV(item.members.flatMap(neighbours));
    units.sort((a, b) => (byLayer ? a.layer - b.layer : 0) || a.order - b.order);
  };

  senders.sort((a, b) => (next.get(b.members[0])?.length ?? 0) - (next.get(a.members[0])?.length ?? 0));
  const layout = () => {
    spans.length = 0;
    let u = 0;
    for (const band of [senders, middle, receivers]) {
      if (!band.length) continue;
      const end = pack(band, u);
      spans.push({ start: u, end });
      u = end + BAND_GAP;
    }
  };
  let best = { miss: Infinity, positions: new Map<string, Point>(), spans: [] as typeof spans };
  const largest = Math.max(ROW, ...middle.map((item) => item.size));
  for (let rows = 4; rows <= 24; rows += 1) {
    tallest = Math.max(largest, ROW * rows);
    layout();
    for (let round = 0; round < 4; round += 1) {
      sortBy(middle, (id) => [...(prev.get(id) ?? []), ...(next.get(id) ?? [])].filter((other) => !inside.has(other)), true);
      sortBy(receivers, (id) => prev.get(id) ?? []);
      sortBy(senders, (id) => next.get(id) ?? []);
      layout();
    }
    const vs = [...positions.values()].map((point) => point.y);
    const length = spans[spans.length - 1].end - spans[0].start + ROW;
    const breadth = Math.max(...vs) - Math.min(...vs) + ROW * 3;
    const miss = Math.abs(Math.log(length / breadth) - goal);
    if (miss < best.miss) best = { miss, positions: new Map(positions), spans: spans.map((span) => ({ ...span })) };
  }
  positions.clear();
  for (const [id, point] of best.positions) positions.set(id, point);
  spans.splice(0, spans.length, ...best.spans);

  const boxed = middle.some((item) => item.members.length > 1);
  const top = Math.min(...[...positions.values()].map((point) => point.y)) - (boxed ? LOOP_MARGIN / 2 + ROW * 0.6 : ROW * 1.8);
  const labels: [string, Unit[]][] = [["Money enters", senders], ["Passes through", middle], ["Money leaves", receivers]];
  const bands = labels
    .filter(([, units]) => units.length)
    .map(([label, units], index) => ({
      label,
      count: units.reduce((sum, item) => sum + item.members.length, 0),
      // Across, headings sit above their columns; down, above their rows, which are centred on zero.
      at: across ? { x: (spans[index].start + spans[index].end) / 2, y: top } : { x: 0, y: spans[index].start - ROW * 2.6 },
    }));

  const crowded = new Set<string>();
  const outer = (units: Unit[], pick: (...values: number[]) => number) => {
    const edge = pick(...units.map((item) => positions.get(item.members[0])!.x));
    for (const item of units) if (Math.abs(positions.get(item.members[0])!.x - edge) > 1) crowded.add(item.members[0]);
  };
  if (senders.length) outer(senders, Math.min);
  if (receivers.length) outer(receivers, Math.max);
  if (!across) for (const [id, point] of positions) positions.set(id, { x: point.y, y: point.x });
  const circles = groups.filter((group) => group.length > 1).sort((a, b) => b.length - a.length);
  // Labels point away from the drawing: senders' to the outside, receivers' to the outside, a loop's away from its middle.
  const sides = new Map<string, Side>();
  for (const item of senders) if (!crowded.has(item.members[0])) sides.set(item.members[0], across ? "left" : "top");
  for (const item of receivers) if (!crowded.has(item.members[0])) sides.set(item.members[0], across ? "right" : "bottom");
  for (const group of circles) {
    const points = group.map((id) => positions.get(id)!);
    const cx = points.reduce((sum, point) => sum + point.x, 0) / points.length;
    const cy = points.reduce((sum, point) => sum + point.y, 0) / points.length;
    group.forEach((id, index) => {
      const dx = points[index].x - cx;
      const dy = points[index].y - cy;
      // Down the page, side labels would widen a loop's box into its neighbours, so only top and bottom are used.
      sides.set(id, across && Math.abs(dx) > Math.abs(dy) * 1.4 ? (dx > 0 ? "right" : "left") : dy < 0 ? "top" : "bottom");
    });
  }
  return { positions, loops: circles, bands, sides, crowded };
}
