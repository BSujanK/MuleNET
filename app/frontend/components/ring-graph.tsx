"use client";

import { type CSSProperties, type PointerEvent, useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from "react";
import { count, percent } from "../lib/format";
import { columns, roles, type Role, type Side } from "./ring-layout";
import { edgeRgb, type GraphEdge, type GraphNode, hex, type Pair, pairDetails, pairs, ROLES } from "./transfer-graph";
import { Status } from "./ui";

type Point = { x: number; y: number };
type Box = { x: number; y: number; w: number; h: number };
type Camera = { x: number; y: number; w: number };
type TipContent =
  | { kind: "account"; node: GraphNode; role: Role; transfers: number; selfTransfers: number }
  | { kind: "transfer"; pair: Pair };
type Tip = { anchor: Point; content: TipContent };

const HUBS = 6;
/** Below this frame width only the three busiest accounts are named, so their labels do not collide. */
const NARROW = 600;
const NAMED_NEIGHBOURS = 8;
const PAD = 36;
/** The camera never zooms in further than this many times the fitted view. */
const CLOSEST = 2.6;
const FLIGHT = 360;
const CHAR = 6.6;

const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);

/** Grows a box around its centre until it has the frame's shape. */
function shape(box: Box, aspect: number): Box {
  const w = Math.max(box.w, box.h * aspect);
  const h = w / aspect;
  return { x: box.x + box.w / 2 - w / 2, y: box.y + box.h / 2 - h / 2, w, h };
}

function bounds(points: { x: number; y: number; r: number }[]): Box {
  const x1 = Math.min(...points.map((p) => p.x - p.r));
  const y1 = Math.min(...points.map((p) => p.y - p.r));
  const x2 = Math.max(...points.map((p) => p.x + p.r));
  const y2 = Math.max(...points.map((p) => p.y + p.r));
  return { x: x1, y: y1, w: x2 - x1, h: y2 - y1 };
}

type Cable = { pair: Pair; d: string; arrow: string; color: string; alpha: number; width: number };

/**
 * A cable from one account to another: an S-curve along the flow, or a curve bowed toward the middle of the loop
 * both accounts share. It stops short of the receiving account so its arrowhead sits on the account's rim.
 */
function cable(a: Point, b: Point, rb: number, across: boolean, bend: number, middle?: Point) {
  let c1: Point;
  let c2: Point;
  if (middle) {
    const mid = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
    c1 = c2 = { x: mid.x + (middle.x - mid.x) * 0.45, y: mid.y + (middle.y - mid.y) * 0.45 };
  } else if (across) {
    const dx = Math.max(28, Math.abs(b.x - a.x) * 0.5);
    c1 = { x: a.x + dx, y: a.y + bend };
    c2 = { x: b.x - dx, y: b.y + bend };
  } else {
    const dy = Math.max(28, Math.abs(b.y - a.y) * 0.5);
    c1 = { x: a.x + bend, y: a.y + dy };
    c2 = { x: b.x + bend, y: b.y - dy };
  }
  const length = Math.hypot(b.x - c2.x, b.y - c2.y) || 1;
  const v = { x: (b.x - c2.x) / length, y: (b.y - c2.y) / length };
  const tip = { x: b.x - v.x * (rb + 1), y: b.y - v.y * (rb + 1) };
  const base = { x: tip.x - v.x * 5, y: tip.y - v.y * 5 };
  const side = { x: -v.y * 2.6, y: v.x * 2.6 };
  const f = (p: Point) => `${p.x.toFixed(1)} ${p.y.toFixed(1)}`;
  return {
    d: `M${f(a)} C${f(c1)} ${f(c2)} ${f(base)}`,
    arrow: `M${f(tip)} L${f({ x: base.x + side.x, y: base.y + side.y })} L${f({ x: base.x - side.x, y: base.y - side.y })}Z`,
  };
}

function Label({ at, side, text, strong, protect }: { at: Point; side: Side; text: string; strong?: boolean; protect?: boolean }) {
  const w = text.length * CHAR + 10;
  const x = side === "left" ? -(w + 5) : side === "right" ? 5 : -w / 2;
  const y = side === "top" ? -21 : side === "bottom" ? 5 : -8;
  return (
    <g transform={`translate(${at.x.toFixed(1)} ${at.y.toFixed(1)})`} className="ring-label" data-tooltip-account={protect ? text : undefined}>
      <g className="ring-scaled">
        <rect x={x} y={y} width={w} height={16} rx={5} className={strong ? "ring-chip strong" : "ring-chip"} />
        <text x={x + 5} y={y + 11.5}>{text}</text>
      </g>
    </g>
  );
}

function tipOffset(anchor: number, frameLength: number, cardLength: number) {
  const inset = 10;
  const gap = 14;
  const limit = frameLength - cardLength - inset;
  const after = anchor + gap;
  const before = anchor - gap - cardLength;
  return Math.max(inset, Math.min(after <= limit ? after : before, limit));
}

function overlap(a: Box, b: Box) {
  const w = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x);
  const h = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
  return Math.max(0, w) * Math.max(0, h);
}

function accountTipPosition(frame: HTMLElement, account: string, card: Box) {
  const frameRect = frame.getBoundingClientRect();
  const scale = frameRect.width && frame.offsetWidth ? frameRect.width / frame.offsetWidth : 1;
  const origin = { x: frameRect.left + frame.clientLeft * scale, y: frameRect.top + frame.clientTop * scale };
  const focus: Box[] = [];
  const neighbours: Box[] = [];
  const otherLabels: Box[] = [];
  for (const element of frame.querySelectorAll<SVGElement>("[data-tooltip-account], .ring-label, .ring-heading")) {
    const rect = element.getBoundingClientRect();
    if (!rect.width || !rect.height) continue;
    const id = element.dataset.tooltipAccount;
    const group = id === account ? focus : id ? neighbours : otherLabels;
    group.push({ x: (rect.left - origin.x) / scale, y: (rect.top - origin.y) / scale, w: rect.width / scale, h: rect.height / scale });
  }
  if (!focus.length) return card;

  const left = Math.min(...focus.map((box) => box.x));
  const right = Math.max(...focus.map((box) => box.x + box.w));
  const top = Math.min(...focus.map((box) => box.y));
  const bottom = Math.max(...focus.map((box) => box.y + box.h));
  const centerX = (left + right - card.w) / 2;
  const centerY = (top + bottom - card.h) / 2;
  const inset = 10;
  const gap = 12;
  const maxX = Math.max(inset, frame.clientWidth - card.w - inset);
  const maxY = Math.max(inset, frame.clientHeight - card.h - inset);
  const xs = [centerX, centerX - card.w / 2, centerX + card.w / 2];
  const ys = [centerY, centerY - card.h / 2, centerY + card.h / 2];
  const options = [
    ...ys.flatMap((y) => [[right + gap, y], [left - card.w - gap, y]]),
    ...xs.flatMap((x) => [[x, bottom + gap], [x, top - card.h - gap]]),
    [inset, inset], [maxX, inset], [inset, maxY], [maxX, maxY],
  ].map(([x, y]) => ({ ...card, x: Math.max(inset, Math.min(maxX, x)), y: Math.max(inset, Math.min(maxY, y)) }));
  const clear = options.filter((option) => focus.every((box) => !overlap(option, box)));
  const viewport = { x: -origin.x / scale, y: -origin.y / scale, w: window.innerWidth / scale, h: window.innerHeight / scale };
  const placements = clear.length ? clear : options;
  const area = card.w * card.h;
  const visible = placements.filter((option) => overlap(option, viewport) >= area - 0.5);
  const candidates = visible.length ? visible : placements;
  const clearNeighbours = candidates.filter((option) => neighbours.every((box) => !overlap(option, box)));
  const cost = (option: Box) => {
    const outside = area - overlap(option, viewport);
    const covered = neighbours.reduce((total, box) => total + overlap(option, box), 0);
    const labels = otherLabels.reduce((total, box) => total + overlap(option, box), 0);
    return outside * (neighbours.length + 1) + covered + labels / 8 + Math.hypot(option.x - centerX, option.y - centerY);
  };
  return (clearNeighbours.length ? clearNeighbours : candidates).reduce((best, option) => cost(option) < cost(best) ? option : best);
}

function RingTooltip({ tip, size, selected, selectable }: {
  tip: Tip; size: { w: number; h: number }; selected: string | null; selectable: boolean;
}) {
  const card = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const element = card.current;
    const frame = element?.parentElement;
    if (!element || !frame) return;
    const w = element.offsetWidth;
    const h = element.offsetHeight;
    const cardBox = { x: tipOffset(tip.anchor.x, frame.clientWidth, w), y: tipOffset(tip.anchor.y, frame.clientHeight, h), w, h };
    const position = tip.content.kind === "account" ? accountTipPosition(frame, tip.content.node.id, cardBox) : cardBox;
    element.style.left = `${position.x}px`;
    element.style.top = `${position.y}px`;
    element.style.visibility = "visible";
  }, [tip, size, selected, selectable]);

  const { content } = tip;
  if (content.kind === "account") {
    const { node, role, transfers, selfTransfers } = content;
    const linkedToLaundering = Boolean(node.label_touch);
    return (
      <div className="ring-tooltip" role="tooltip" ref={card}>
        <div className="ring-tooltip-header">
          <strong className="mono">{node.id}</strong>
          <span className="ring-tooltip-role">
            <i style={{ backgroundColor: hex(ROLES[role].rgb) }} aria-hidden="true" />
            {ROLES[role].label}
          </span>
        </div>
        <dl className="ring-tooltip-details">
          <div><dt>Risk</dt><dd className="mono">{node.risk === null ? "Unavailable" : percent(node.risk)}</dd></div>
          <div><dt>Bank</dt><dd className="mono">{node.bank}</dd></div>
          <div><dt>Transfers in ring</dt><dd className="mono">{count(transfers)}</dd></div>
          {selfTransfers > 0 && <div><dt>Self-transfers</dt><dd>{count(selfTransfers)} · hidden in graph</dd></div>}
        </dl>
        {(linkedToLaundering || selectable) && (
          <div className="ring-tooltip-footer">
            {linkedToLaundering && <span className="ring-tooltip-flag">Linked to known laundering</span>}
            {selectable && <span>{selected === node.id ? "Click to clear filter" : "Click to filter transfers"}</span>}
          </div>
        )}
      </div>
    );
  }

  const { pair } = content;
  const details = pairDetails(pair);
  const single = pair.transfers.length === 1;
  return (
    <div className="ring-tooltip ring-transfer-tooltip" role="tooltip" ref={card}>
      <div className="ring-tooltip-header">
        <strong>{details.title}</strong>
        <dl className="ring-tooltip-details ring-tooltip-route">
          <div><dt>From</dt><dd className="mono">{pair.source}</dd></div>
          <div><dt>To</dt><dd className="mono">{pair.target}</dd></div>
        </dl>
      </div>
      <dl className="ring-tooltip-details">
        <div><dt>{single ? "Time (UTC)" : "First transfer (UTC)"}</dt><dd className="mono">{details.start}</dd></div>
        {details.end && <div><dt>Last transfer (UTC)</dt><dd className="mono">{details.end}</dd></div>}
        <div><dt>{single ? "Paid" : "Total paid"}</dt><dd className="mono">{details.paid ?? (single ? "No USD rate" : "Missing USD rates")}</dd></div>
        <div><dt>{details.probabilityLabel}</dt><dd className="mono">{details.probability ?? "Unavailable"}</dd></div>
      </dl>
      {details.status && <div className={`ring-tooltip-footer${pair.known ? " ring-tooltip-flag" : ""}`}>{details.status}</div>}
    </div>
  );
}

export function RingGraph({
  nodes, edges, label, summary, selected = null, onSelect,
}: {
  nodes: GraphNode[]; edges: GraphEdge[]; label: string; summary: string;
  selected?: string | null; onSelect?: (id: string | null) => void;
}) {
  const uid = useId().replace(/:/g, "");
  const frame = useRef<HTMLDivElement>(null);
  const svg = useRef<SVGSVGElement>(null);
  const camera = useRef<Camera>({ x: 0, y: 0, w: 1 });
  const flight = useRef(0);
  const drag = useRef<{ x: number; y: number; scale: number; moved: boolean } | null>(null);
  const [size, setSize] = useState({ w: 0, h: 0 });
  const [hover, setHover] = useState<string | null>(null);
  const [tip, setTip] = useState<Tip | null>(null);
  const [still, setStill] = useState(false);
  const [paused, setPaused] = useState(false);

  useEffect(() => {
    const query = matchMedia("(prefers-reduced-motion: reduce)");
    const update = () => setStill(query.matches);
    update();
    query.addEventListener("change", update);
    return () => query.removeEventListener("change", update);
  }, []);

  useEffect(() => {
    const element = frame.current;
    if (!element) return;
    const observer = new ResizeObserver(() => {
      const w = element.clientWidth;
      const h = element.clientHeight;
      setSize((previous) => previous.w === w && previous.h === h ? previous : { w, h });
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  const aspect = size.w && size.h ? Math.round((size.w / size.h) * 10) / 10 : 2;
  const narrow = size.w > 0 && size.w < NARROW;

  const scene = useMemo(() => {
    const role = roles(nodes, edges);
    const drawn = pairs(edges);
    const degree = new Map<string, number>(nodes.map((node) => [node.id, 0]));
    const own = new Map<string, number>();
    for (const edge of edges) {
      if (edge.source === edge.target) own.set(edge.source, (own.get(edge.source) ?? 0) + 1);
      degree.set(edge.source, (degree.get(edge.source) ?? 0) + 1);
      if (edge.target !== edge.source) degree.set(edge.target, (degree.get(edge.target) ?? 0) + 1);
    }
    const most = Math.max(1, ...degree.values());
    const radius = new Map(nodes.map((node) => [node.id, 4 + 7 * Math.sqrt((degree.get(node.id) ?? 0) / most)]));
    const across = aspect >= 1;
    const placed = columns(nodes.map((node) => node.id), drawn, aspect);
    const at = (id: string) => placed.positions.get(id)!;

    const loopOf = new Map<string, number>();
    const middles = placed.loops.map((group, index) => {
      for (const id of group) loopOf.set(id, index);
      const points = group.map(at);
      return { x: points.reduce((s, p) => s + p.x, 0) / points.length, y: points.reduce((s, p) => s + p.y, 0) / points.length };
    });
    const boxes = placed.loops.map((group) => {
      const box = bounds(group.map((id) => ({ ...at(id), r: radius.get(id)! + 12 })));
      return { ...box, members: group };
    });

    const keys = new Set(drawn.map((pair) => `${pair.source}>${pair.target}`));
    const busy = drawn.length > 60;
    const cables: Cable[] = drawn.map((pair) => {
      const prob = pair.prob ?? 0;
      const mutual = keys.has(`${pair.target}>${pair.source}`);
      const shared = loopOf.get(pair.source) !== undefined && loopOf.get(pair.source) === loopOf.get(pair.target);
      const { d, arrow } = cable(
        at(pair.source), at(pair.target), radius.get(pair.target)!, across,
        mutual ? (pair.source < pair.target ? 6 : -6) : 0,
        shared ? middles[loopOf.get(pair.source)!] : undefined,
      );
      return {
        pair, d, arrow,
        color: hex(edgeRgb(pair.prob)),
        alpha: busy ? 0.3 + 0.45 * prob : 0.5 + 0.45 * prob,
        width: 1 + 2.4 * Math.min(1, (pair.transfers.length - 1) / 7),
      };
    });

    const neighbours = new Map<string, Set<string>>(nodes.map((node) => [node.id, new Set([node.id])]));
    for (const pair of drawn) {
      neighbours.get(pair.source)!.add(pair.target);
      neighbours.get(pair.target)!.add(pair.source);
    }
    const hubs = new Set(
      [...nodes]
        .filter((node) => !placed.crowded.has(node.id))
        .sort((a, b) => (degree.get(b.id) ?? 0) - (degree.get(a.id) ?? 0))
        .slice(0, nodes.length <= 18 ? nodes.length : narrow ? 3 : HUBS)
        .map((node) => node.id),
    );

    const content = bounds([
      ...nodes.map((node) => ({ ...at(node.id), r: radius.get(node.id)! })),
      ...boxes.map((box) => ({ x: box.x + box.w / 2, y: box.y + box.h / 2, r: Math.max(box.w, box.h) / 2 })),
      ...placed.bands.map((band) => ({ ...band.at, r: 16 })),
    ]);
    // Leave room for the labels outside the outer columns.
    const room = across ? { x: 110, y: 20 } : { x: 20, y: 30 };
    const whole = { x: content.x - room.x, y: content.y - room.y, w: content.w + 2 * room.x, h: content.h + 2 * room.y };
    return { role, drawn, degree, own, radius, placed, boxes, cables, neighbours, hubs, whole, across, at };
  }, [nodes, edges, aspect, narrow]);

  const fitted = useMemo(() => {
    if (!size.w) return null;
    const ratio = size.w / size.h;
    const padded = { x: scene.whole.x - PAD, y: scene.whole.y - PAD, w: scene.whole.w + 2 * PAD, h: scene.whole.h + 2 * PAD };
    return shape(padded, ratio);
  }, [scene, size]);

  const apply = (view: Camera) => {
    camera.current = view;
    const element = svg.current;
    if (!element || !size.w) return;
    element.setAttribute("viewBox", `${view.x} ${view.y} ${view.w} ${(view.w * size.h) / size.w}`);
    element.style.setProperty("--inv", String(view.w / size.w));
  };

  const fly = (to: Camera, duration = FLIGHT) => {
    cancelAnimationFrame(flight.current);
    flight.current = 0;
    const from = camera.current;
    if (still || duration === 0 || (from.x === to.x && from.y === to.y && from.w === to.w)) {
      apply(to);
      return;
    }
    const start = performance.now();
    const step = (time: number) => {
      const t = ease(Math.min(1, (time - start) / duration));
      apply({ x: from.x + (to.x - from.x) * t, y: from.y + (to.y - from.y) * t, w: from.w + (to.w - from.w) * t });
      flight.current = t < 1 ? requestAnimationFrame(step) : 0;
    };
    flight.current = requestAnimationFrame(step);
  };

  useLayoutEffect(() => {
    if (fitted) apply(fitted);
    // `apply` reads the size that `fitted` was made from.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [fitted]);

  useEffect(() => {
    if (!fitted) return;
    if (!selected || !scene.neighbours.has(selected)) {
      fly(fitted);
      return;
    }
    const hood = [...scene.neighbours.get(selected)!].map((id) => ({ ...scene.at(id), r: scene.radius.get(id)! + 40 }));
    const box = shape(bounds(hood), size.w / size.h);
    const w = Math.min(fitted.w, Math.max(fitted.w / CLOSEST, box.w));
    fly({ x: box.x + box.w / 2 - w / 2, y: box.y + box.h / 2 - (w * size.h) / size.w / 2, w });
    // Fly only when the picked account or the fitted view changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selected, fitted]);

  useEffect(() => () => cancelAnimationFrame(flight.current), []);

  const zoom = (factor: number) => {
    if (!fitted) return;
    const now = camera.current;
    const w = Math.min(fitted.w * 1.6, Math.max(fitted.w / CLOSEST, now.w / factor));
    const h = (now.w * size.h) / size.w;
    const nh = (w * size.h) / size.w;
    fly({ x: now.x + now.w / 2 - w / 2, y: now.y + h / 2 - nh / 2, w }, 260);
  };

  const focused = hover ?? selected;
  const hood = focused ? scene.neighbours.get(focused) : undefined;
  const named = new Set(scene.hubs);
  if (hood && hood.size <= NAMED_NEIGHBOURS + 1) for (const id of hood) named.add(id);
  else if (focused) named.add(focused);
  const moving = !!focused && !still && !paused;
  const litCables = moving ? scene.cables.filter(({ pair }) => pair.source === focused || pair.target === focused) : [];

  const place = (id: string, side: Side | undefined): { at: Point; side: Side } => {
    const point = scene.at(id);
    const r = scene.radius.get(id)!;
    const chosen = side ?? (scene.across ? "bottom" : "right");
    const offset = { left: [-r, 0], right: [r, 0], top: [0, -r], bottom: [0, r] }[chosen];
    return { at: { x: point.x + offset[0], y: point.y + offset[1] }, side: chosen };
  };

  const tipAt = (event: PointerEvent, content: TipContent) => {
    const element = frame.current;
    if (!element || flight.current) return;
    const box = element.getBoundingClientRect();
    const scale = box.width && element.offsetWidth ? box.width / element.offsetWidth : 1;
    setTip({
      content,
      anchor: { x: (event.clientX - box.left) / scale - element.clientLeft, y: (event.clientY - box.top) / scale - element.clientTop },
    });
  };

  const onDown = (event: PointerEvent<SVGRectElement>) => {
    const width = svg.current?.getBoundingClientRect().width;
    drag.current = { x: event.clientX, y: event.clientY, scale: width && size.w ? width / size.w : 1, moved: false };
    event.currentTarget.setPointerCapture(event.pointerId);
  };
  const onMove = (event: PointerEvent<SVGRectElement>) => {
    const start = drag.current;
    if (!start || !size.w) return;
    const dx = event.clientX - start.x;
    const dy = event.clientY - start.y;
    if (!start.moved && Math.hypot(dx, dy) < 4) return;
    start.moved = true;
    cancelAnimationFrame(flight.current);
    flight.current = 0;
    const inv = camera.current.w / (size.w * start.scale);
    apply({ ...camera.current, x: camera.current.x - dx * inv, y: camera.current.y - dy * inv });
    drag.current = { ...start, x: event.clientX, y: event.clientY, moved: true };
    setTip(null);
  };
  const onUp = () => {
    if (drag.current && !drag.current.moved && selected) onSelect?.(null);
    drag.current = null;
  };

  if (!nodes.length) return <><p className="section-note">{summary}</p><Status>No graph nodes are available.</Status></>;

  const glass = (key: Role) => `${uid}-glass-${key}`;
  return (
    <>
      <p className="section-note">{summary}</p>
      <div className="graph-frame ring-frame" ref={frame}>
        <svg ref={svg} className="ring-graph" role="img" aria-label={label} preserveAspectRatio="xMidYMid meet">
          <defs>
            <pattern id={`${uid}-dots`} width={22} height={22} patternUnits="userSpaceOnUse">
              <circle cx={1} cy={1} r={0.9} className="ring-dot" />
            </pattern>
            {(Object.keys(ROLES) as Role[]).map((key) => {
              const color = hex(ROLES[key].rgb);
              return (
                <radialGradient key={key} id={glass(key)} cx="36%" cy="30%" r="78%">
                  <stop offset="0%" stopColor="#ffffff" stopOpacity={0.6} />
                  <stop offset="32%" stopColor={color} stopOpacity={0.5} />
                  <stop offset="78%" stopColor={color} stopOpacity={0.14} />
                  <stop offset="100%" stopColor="#06100c" stopOpacity={0.9} />
                </radialGradient>
              );
            })}
          </defs>

          <rect
            x={-1e5} y={-1e5} width={2e5} height={2e5} fill={`url(#${uid}-dots)`} className="ring-ground"
            onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={() => { drag.current = null; }}
          />

          {scene.boxes.map((box, index) => (
            <rect
              key={index} x={box.x} y={box.y} width={box.w} height={box.h} rx={14}
              className={`ring-loop${hood && !box.members.some((id) => hood.has(id)) ? " faded" : ""}`}
            />
          ))}

          <g className="ring-cables">
            {scene.cables.map((item) => {
              const lit = !!focused && (item.pair.source === focused || item.pair.target === focused);
              return (
                <g key={item.pair.id} className={hood && !lit ? "faded" : undefined}>
                  {lit && <path d={item.d} className="ring-cable-halo" stroke={item.color} strokeWidth={item.width + 4} vectorEffect="non-scaling-stroke" />}
                  <path
                    d={item.d} className="ring-cable" stroke={item.color} strokeWidth={item.width}
                    vectorEffect="non-scaling-stroke" opacity={lit ? 1 : item.alpha}
                  />
                  <path d={item.arrow} fill={item.color} opacity={lit ? 1 : item.alpha} />
                  <path
                    d={item.d} className="ring-hit" vectorEffect="non-scaling-stroke"
                    onPointerEnter={(event) => tipAt(event, { kind: "transfer", pair: item.pair })}
                    onPointerLeave={() => setTip(null)}
                  />
                </g>
              );
            })}
          </g>

          {litCables.length > 0 && (
            <g className="ring-pulses" aria-hidden="true">
              {litCables.map((item, index) => (
                  <g key={item.pair.id} style={{ "--delay": `${(index * -0.37).toFixed(2)}s` } as CSSProperties}>
                    <path d={item.d} pathLength={100} className="ring-pulse halo" vectorEffect="non-scaling-stroke" />
                    <path d={item.d} pathLength={100} className="ring-pulse" vectorEffect="non-scaling-stroke" />
                  </g>
                ))}
            </g>
          )}

          {nodes.map((node) => {
            const role = scene.role.get(node.id)!;
            const point = scene.at(node.id);
            const r = scene.radius.get(node.id)!;
            const color = hex(ROLES[role].rgb);
            const picked = node.id === selected;
            return (
              <g
                key={node.id} transform={`translate(${point.x.toFixed(1)} ${point.y.toFixed(1)})`}
                className={`ring-node${hood && !hood.has(node.id) ? " faded" : ""}${node.id === focused ? " focus" : ""}`}
                onPointerEnter={(event) => {
                  if (flight.current) return;
                  setHover(node.id);
                  tipAt(event, {
                    kind: "account", node, role,
                    transfers: scene.degree.get(node.id) ?? 0, selfTransfers: scene.own.get(node.id) ?? 0,
                  });
                }}
                onPointerLeave={() => { setHover(null); setTip(null); }}
                onClick={() => { setHover(null); setTip(null); onSelect?.(picked ? null : node.id); }}
              >
                <g className="ring-body">
                  <circle r={r + 5} fill={color} className="ring-halo" />
                  <circle r={r} fill={`url(#${glass(role)})`} stroke={color} className="ring-glass" vectorEffect="non-scaling-stroke"
                    data-tooltip-account={hover && hood?.has(node.id) ? node.id : undefined} />
                  <circle r={r} fill={color} className={picked ? "ring-flood on" : "ring-flood"} />
                  <circle r={r * 0.42} cx={-r * 0.28} cy={-r * 0.32} className="ring-shine" />
                </g>
                {picked && !still && <circle key={selected} r={r} stroke={color} className="ring-flash" vectorEffect="non-scaling-stroke" />}
              </g>
            );
          })}

          <g className="ring-labels" aria-hidden="true">
            {[...named].map((id) => {
              const { at, side } = place(id, scene.placed.sides.get(id));
              return <Label key={id} at={at} side={side} text={id} strong={id === focused} protect={!!hover && hood?.has(id)} />;
            })}
            {scene.placed.bands.map((band) => (
              <g key={band.label} transform={`translate(${band.at.x.toFixed(1)} ${band.at.y.toFixed(1)})`}>
                <g className="ring-scaled">
                  <text className="ring-heading" textAnchor="middle" y={4}>
                    {band.label} <tspan className="ring-count">{count(band.count)}</tspan>
                  </text>
                </g>
              </g>
            ))}
          </g>
        </svg>
        {tip && <RingTooltip tip={tip} size={size} selected={selected} selectable={!!onSelect} />}
      </div>
      <div className="graph-controls">
        <div className="graph-legend">
          {(Object.keys(ROLES) as Role[]).map((key) => (
            <span key={key}><i className="legend-role" style={{ background: hex(ROLES[key].rgb) }} aria-hidden="true" /> {ROLES[key].label}</span>
          ))}
          <span><i className="legend-score" aria-hidden="true" /> Highest probability, amber to coral</span>
          {scene.boxes.length > 0 && <span><i className="legend-loop" aria-hidden="true" /> Box: money goes round these accounts</span>}
          <span className="muted">Size: transfers made · Line width: transfers between the pair · Pick an account to follow its money</span>
        </div>
        <div className="button-group" role="group" aria-label="Graph view">
          {!still && <button type="button" onClick={() => setPaused((value) => !value)}>{paused ? "Play flow" : "Pause flow"}</button>}
          <button type="button" onClick={() => zoom(1 / 1.3)}>Zoom out</button>
          <button type="button" onClick={() => zoom(1.3)}>Zoom in</button>
          <button type="button" onClick={() => fitted && fly(fitted, 420)}>Fit graph</button>
        </div>
      </div>
    </>
  );
}
