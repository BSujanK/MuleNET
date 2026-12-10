"use client";

import cytoscape, { type Core, type EdgeSingular, type EventObject, type LayoutOptions, type NodeSingular } from "cytoscape";
import dagre from "cytoscape-dagre";
import { useEffect, useRef, useState } from "react";
import { count, decimal, percent, timestamp } from "../lib/format";
import type { RingEdge, RingNode } from "../lib/types";
import { columns, roles, type Role } from "./ring-layout";
import { Status } from "./ui";

cytoscape.use(dagre);

export type GraphNode = Omit<RingNode, "risk" | "label_touch"> & {
  risk: number | null;
  label_touch: number | null;
};
export type GraphEdge = Omit<RingEdge, "is_laundering" | "amount"> & {
  amount: number | null;
  is_laundering: number | null;
  currency?: string;
};

export const paidLine = (edge: GraphEdge) =>
  edge.amount === null ? "Paid: no USD rate" : `Paid ${decimal(edge.amount)}${edge.currency ? ` ${edge.currency}` : ""}`;

type Rgb = [number, number, number];
const AMBER: Rgb = [255, 184, 107];
const CORAL: Rgb = [255, 98, 120];
const GREY: Rgb = [146, 144, 141];
const clamp01 = (value: number) => Math.max(0, Math.min(1, value));
const mix = (a: Rgb, b: Rgb, t: number): Rgb => a.map((v, i) => Math.round(v + (b[i] - v) * clamp01(t))) as Rgb;
export const hex = (rgb: Rgb) => `#${rgb.map((v) => v.toString(16).padStart(2, "0")).join("")}`;

/** Edge colour: amber to coral as the transfer's probability rises, as elsewhere in the app. */
export const edgeRgb = (prob: number | null): Rgb => (prob === null ? GREY : mix(AMBER, CORAL, prob));

export { roles, type Role } from "./ring-layout";
export const ROLES: Record<Role, { label: string; rgb: Rgb }> = {
  source: { label: "Sends only", rgb: [86, 180, 233] },
  through: { label: "Passes money on", rgb: [236, 232, 246] },
  sink: { label: "Receives only", rgb: [61, 214, 163] },
};

type Pair = { id: string; source: string; target: string; transfers: GraphEdge[]; prob: number | null; known: number };

/**
 * One drawn edge per sender and receiver, so repeated transfers do not fan out into bundles. Transfers from an
 * account to itself are left out of the drawing and counted in the account's tooltip.
 */
function pairs(edges: GraphEdge[]): Pair[] {
  const grouped = new Map<string, Pair>();
  for (const edge of edges) {
    if (edge.source === edge.target) continue;
    const key = `${edge.source}>${edge.target}`;
    let pair = grouped.get(key);
    if (!pair) {
      pair = { id: `pair-${grouped.size}`, source: edge.source, target: edge.target, transfers: [], prob: null, known: 0 };
      grouped.set(key, pair);
    }
    pair.transfers.push(edge);
    if (edge.prob !== null) pair.prob = Math.max(pair.prob ?? 0, edge.prob);
    if (edge.is_laundering) pair.known += 1;
  }
  return [...grouped.values()];
}

/** Large graphs read better with a force layout; small ones keep the left-to-right flow. */
const FLOW_LIMIT = 18;
const HUBS = 6;
/** Below this frame width only the three busiest accounts are named, so their labels do not collide. */
const NARROW = 600;
const NAMED_NEIGHBOURS = 8;
/** Largest dot in the column layout, in layout units: it stays inside the layout's 26-unit rows. */
const ROW_ROOM = 22;
const PADDING = 36;

function layoutFor(size: number): LayoutOptions {
  if (size <= FLOW_LIMIT) {
    return { name: "dagre", rankDir: "LR", rankSep: 150, nodeSep: 44, acyclicer: "greedy", padding: PADDING, fit: false } as LayoutOptions;
  }
  return {
    name: "cose", animate: false, randomize: false, fit: false, padding: PADDING, nodeDimensionsIncludeLabels: true,
    nodeRepulsion: () => 16000, idealEdgeLength: () => 78, edgeElasticity: () => 90,
    nodeOverlap: 16, gravity: 0.8, numIter: 1800, componentSpacing: 70,
  } as LayoutOptions;
}

type Point = { x: number; y: number };
type Tooltip = { title: string; lines: string[]; left: number; top: number };

function pointOnEdge(points: Point[], t: number): Point {
  if (points.length === 2) {
    const [a, b] = points;
    return { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t };
  }
  if (points.length === 3) {
    const [a, c, b] = points;
    const u = 1 - t;
    return { x: u * u * a.x + 2 * u * t * c.x + t * t * b.x, y: u * u * a.y + 2 * u * t * c.y + t * t * b.y };
  }
  const scaled = t * (points.length - 1);
  const index = Math.min(points.length - 2, Math.floor(scaled));
  const local = scaled - index;
  const a = points[index], b = points[index + 1];
  return { x: a.x + (b.x - a.x) * local, y: a.y + (b.y - a.y) * local };
}

export function TransferGraph({
  nodes, edges, label, summary, center, selected = null, onSelect, flow = false,
}: {
  nodes: GraphNode[]; edges: GraphEdge[]; label: string; summary: string; center?: string;
  selected?: string | null; onSelect?: (id: string | null) => void;
  /** Lay the accounts out as money flow: senders, then accounts passing money on, then receivers. */
  flow?: boolean;
}) {
  const container = useRef<HTMLDivElement>(null);
  const overlay = useRef<HTMLCanvasElement>(null);
  const core = useRef<Core | null>(null);
  const focus = useRef<{ hover: string | null; selected: string | null }>({ hover: null, selected });
  const select = useRef(onSelect);
  const refocus = useRef<() => void>(() => {});
  const [tooltip, setTooltip] = useState<Tooltip | null>(null);
  const [error, setError] = useState(false);

  useEffect(() => { select.current = onSelect; }, [onSelect]);

  useEffect(() => {
    const element = container.current;
    const canvas = overlay.current;
    if (!element || !canvas || !nodes.length) return;
    let graph: Core | undefined;
    let observer: ResizeObserver | undefined;
    let frame = 0;
    let flowFrame = 0;
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    try {
      const role = roles(nodes, edges);
      const drawn = pairs(edges);
      const degree = new Map<string, number>(nodes.map((node) => [node.id, 0]));
      const own = new Map<string, number>();
      for (const edge of edges) {
        if (edge.source === edge.target) own.set(edge.source, (own.get(edge.source) ?? 0) + 1);
        degree.set(edge.source, (degree.get(edge.source) ?? 0) + 1);
        if (edge.target !== edge.source) degree.set(edge.target, (degree.get(edge.target) ?? 0) + 1);
      }
      const hubs = new Set([...nodes].sort((a, b) => (degree.get(b.id) ?? 0) - (degree.get(a.id) ?? 0)).slice(0, nodes.length <= FLOW_LIMIT ? nodes.length : element.clientWidth < NARROW ? 3 : HUBS).map((node) => node.id));
      if (center) hubs.add(center);
      const most = Math.max(1, ...degree.values());
      const radius = Math.max(120, nodes.length * 9);
      const placed = flow ? columns(nodes.map((node) => node.id), drawn, element.clientWidth / element.clientHeight) : null;
      const loopOf = new Map<string, string>();
      placed?.loops.forEach((group, index) => group.forEach((id) => loopOf.set(id, `loop-${index}`)));
      // Many crossing lines read as a mass; quieter lines let the lit ones and the layout show through.
      const [base, gain] = drawn.length > 60 ? [0.22, 0.5] : [0.45, 0.5];

      /**
       * Sizes are scaled by k so that, once the graph is fitted, nodes, lines and labels keep their screen size. In the
       * column layout the largest dot is held inside its row so neighbours never touch.
       */
      const sheet = (k: number): cytoscape.StylesheetJson => {
      const largest = flow ? Math.min(30 * k, ROW_ROOM) : 30 * k;
      const smallest = Math.min(10 * k, largest / 2);
      return [
      {
        selector: "node",
        style: {
          width: `mapData(size, 0, ${most}, ${smallest}, ${largest})`, height: `mapData(size, 0, ${most}, ${smallest}, ${largest})`,
          "background-color": "data(color)",
          "border-width": smallest / 5, "border-color": "#0b0d12", "min-zoomed-font-size": 7,
          label: "", "font-family": `${getComputedStyle(element).getPropertyValue("--font-mono")}, monospace`,
          "font-size": 10 * k, color: "#e9e7f0",
          "text-valign": "bottom", "text-margin-y": 5 * k,
          "text-background-color": "#0b0d12", "text-background-opacity": 0.85,
          "text-background-padding": `${2 * k}px`, "text-background-shape": "roundrectangle",
          "transition-property": "opacity", "transition-duration": 160,
        },
      },
      { selector: "node.hub, node.named", style: { label: "data(label)" } },
      {
        selector: "node[side]",
        style: {
          "text-valign": (node: NodeSingular) => (node.data("side") === "top" ? "top" : node.data("side") === "bottom" ? "bottom" : "center"),
          "text-halign": (node: NodeSingular) => (node.data("side") === "left" ? "left" : node.data("side") === "right" ? "right" : "center"),
          "text-margin-y": (node: NodeSingular) => (node.data("side") === "top" ? -5 * k : node.data("side") === "bottom" ? 5 * k : 0),
          "text-margin-x": (node: NodeSingular) => (node.data("side") === "left" ? -5 * k : node.data("side") === "right" ? 5 * k : 0),
        },
      },
      { selector: "node.center", style: { "border-color": "#fbfaf8", "border-width": 2.5 * k } },
      {
        selector: "node.focus",
        style: {
          "border-color": "#fbfaf8", "border-width": 2.5 * k, "z-index": 20,
          "underlay-color": "data(color)", "underlay-opacity": 0.3, "underlay-padding": 6 * k, "underlay-shape": "ellipse",
        },
      },
      {
        selector: "edge",
        style: {
          width: `mapData(count, 1, 8, ${1.2 * k}, ${4 * k})`, "curve-style": "bezier", "control-point-step-size": 26 * k,
          "line-color": "data(color)", "line-opacity": (edge: EdgeSingular) => edge.data("alpha"),
          "target-arrow-shape": "triangle", "target-arrow-color": "data(color)", "arrow-scale": 0.75,
          "transition-property": "opacity, line-opacity", "transition-duration": 160,
        },
      },
      { selector: "edge.lit", style: { "line-opacity": 1, "z-index": 10 } },
      { selector: ".faded", style: { opacity: 0.1 } },
      {
        selector: "node.frame",
        style: {
          events: "no", label: "data(label)", width: 1, height: 1, "background-opacity": 0, "border-width": 0,
          "font-family": `${getComputedStyle(element).getPropertyValue("--font-sans")}, sans-serif`,
          "font-size": 11 * k, "font-weight": 600, color: "#a9a6b8", "text-background-opacity": 0,
        },
      },
      { selector: "node.heading", style: { "text-valign": "center", "text-margin-y": 0, "font-size": 12 * k, color: "#d9d6e4" } },
      {
        selector: "node.loop",
        style: {
          shape: "round-rectangle", "background-color": "#ffffff", "background-opacity": 0.035,
          "border-width": 1 * k, "border-color": "#ffffff", "border-opacity": 0.13,
          padding: `${10 * k}px`,
        },
      },
      ];
      };

      graph = cytoscape({
        container: element,
        elements: [
          ...(placed?.loops ?? []).map((group, index) => ({
            data: { id: `loop-${index}`, label: "", size: 0, color: "#ffffff" },
            classes: "frame loop",
          })),
          ...(placed?.bands ?? []).map((band, index) => ({
            data: { id: `band-${index}`, label: `${band.label} · ${count(band.count)}`, size: 0, color: "#ffffff" },
            position: band.at,
            classes: "frame heading",
          })),
          ...nodes.map((node, index) => {
            const angle = (2 * Math.PI * index) / nodes.length;
            return {
              data: {
                id: node.id, label: node.id, size: degree.get(node.id) ?? 0, color: hex(ROLES[role.get(node.id)!].rgb), record: node,
                parent: loopOf.get(node.id), side: placed?.sides.get(node.id),
              },
              position: placed?.positions.get(node.id) ?? { x: Math.cos(angle) * radius, y: Math.sin(angle) * radius },
              classes: [node.id === center ? "center" : "", hubs.has(node.id) && !placed?.crowded.has(node.id) ? "hub" : ""].join(" ").trim(),
            };
          }),
          ...drawn.map((pair) => ({
            data: {
              id: pair.id, source: pair.source, target: pair.target, record: pair,
              count: pair.transfers.length, color: hex(edgeRgb(pair.prob)), alpha: base + gain * (pair.prob ?? 0),
            },
          })),
        ],
        layout: { name: "preset" },
        minZoom: 0.12,
        maxZoom: 2.6,
        userZoomingEnabled: false,
        boxSelectionEnabled: false,
        style: sheet(1),
      });
      const cy = graph;
      core.current = cy;

      const arrange = () => {
        if (!flow && nodes.length > FLOW_LIMIT) {
          // When the force layout comes out in the other orientation from the frame, turn it on its side, which keeps every
          // distance, then stretch what is left toward the frame's shape so it uses the width.
          const tall = cy.nodes().boundingBox({ includeLabels: false });
          if ((tall.h > tall.w) !== (element.clientHeight > element.clientWidth)) {
            const cx = tall.x1 + tall.w / 2;
            const cy0 = tall.y1 + tall.h / 2;
            cy.nodes().positions((node) => ({ x: cx + (node.position("y") - cy0), y: cy0 - (node.position("x") - cx) }));
          }
          const box = cy.nodes().boundingBox({ includeLabels: false });
          const stretch = Math.min(2.2, Math.max(1, (element.clientWidth / element.clientHeight) / (box.w / Math.max(1, box.h))));
          const middle = box.x1 + box.w / 2;
          cy.nodes().positions((node) => ({ x: middle + (node.position("x") - middle) * stretch, y: node.position("y") }));
        }
        cy.fit(undefined, PADDING);
        const scale = Math.min(3, Math.max(0.5, 1 / cy.zoom()));
        if (Math.abs(scale - 1) > 0.05) {
          cy.style(sheet(scale));
          cy.fit(undefined, PADDING);
        }
      };

      const context = canvas.getContext("2d");
      const sizeCanvas = () => {
        const ratio = window.devicePixelRatio || 1;
        canvas.width = Math.round(element.clientWidth * ratio);
        canvas.height = Math.round(element.clientHeight * ratio);
        context?.setTransform(ratio, 0, 0, ratio, 0, 0);
      };
      sizeCanvas();
      let lit: EdgeSingular[] = [];

      const drawFlows = (time: number) => {
        flowFrame = 0;
        if (!context || cy.destroyed()) return;
        context.clearRect(0, 0, element.clientWidth, element.clientHeight);
        if (!lit.length) return;
        const zoom = cy.zoom();
        const pan = cy.pan();
        const toScreen = (p: Point) => ({ x: p.x * zoom + pan.x, y: p.y * zoom + pan.y });
        const width = Math.max(1.6, Math.min(3, 2.2 * zoom));
        lit.forEach((edge, index) => {
          const source = edge.sourceEndpoint();
          const target = edge.targetEndpoint();
          if (!source || !target) return;
          const path = [source, ...((edge.controlPoints() ?? []) as Point[]), target].map(toScreen);
          const t = ((time / 1800) + index * 0.37) % 1;
          const head = pointOnEdge(path, t);
          const tail = pointOnEdge(path, Math.max(0, t - 0.12));
          const fade = Math.min(1, t / 0.1, (1 - t) / 0.1);
          const trail = context.createLinearGradient(tail.x, tail.y, head.x, head.y);
          trail.addColorStop(0, "rgb(255 255 255 / 0)");
          trail.addColorStop(1, `rgb(255 255 255 / ${0.9 * fade})`);
          context.strokeStyle = trail;
          context.lineWidth = width;
          context.lineCap = "round";
          context.beginPath();
          context.moveTo(tail.x, tail.y);
          context.lineTo(head.x, head.y);
          context.stroke();
        });
        flowFrame = requestAnimationFrame(drawFlows);
      };

      const applyFocus = () => {
        const id = focus.current.hover ?? focus.current.selected;
        cy.batch(() => {
          cy.elements().removeClass("faded lit focus named");
          if (!id) return;
          const node = cy.getElementById(id);
          if (node.empty()) return;
          const hood = node.closedNeighborhood();
          cy.elements().not(hood).not(".frame").addClass("faded");
          // Name the neighbours only while their labels can sit apart; a busy account names just itself.
          (hood.nodes().length <= NAMED_NEIGHBOURS + 1 ? hood.nodes() : node).addClass("named");
          node.addClass("focus");
          node.connectedEdges().addClass("lit");
        });
        lit = id && !still ? (cy.getElementById(id).connectedEdges().toArray() as EdgeSingular[]) : [];
        cancelAnimationFrame(flowFrame);
        flowFrame = 0;
        context?.clearRect(0, 0, element.clientWidth, element.clientHeight);
        if (lit.length) flowFrame = requestAnimationFrame(drawFlows);
      };
      refocus.current = applyFocus;

      const show = () => {
        element.style.visibility = "";
        if (still) {
          applyFocus();
          return;
        }
        const sizes = cy.nodes().not(".frame").map((node) => ({ node, size: node.width() }));
        const start = performance.now();
        const reveal = (time: number) => {
          const progress = 1 - (1 - Math.min(1, Math.max(0, time - start) / 420)) ** 3;
          cy.batch(() => {
            for (const { node, size } of sizes) {
              if (progress === 1) node.removeStyle("opacity width height");
              else node.style({ opacity: progress, width: size * (0.8 + 0.2 * progress), height: size * (0.8 + 0.2 * progress) });
            }
          });
          if (progress < 1) frame = requestAnimationFrame(reveal);
          else applyFocus();
        };
        reveal(start);
      };

      // Stretch, fit and size only once the layout has placed the nodes; until then nothing is shown.
      element.style.visibility = "hidden";
      const layout = cy.layout(flow ? { name: "preset" } : layoutFor(nodes.length));
      layout.one("layoutstop", () => {
        if (cy.destroyed()) return;
        arrange();
        show();
      });
      layout.run();

      void document.fonts.ready.then(() => {
        if (!cy.destroyed()) cy.forceRender();
      });
      cy.on("mouseover tap", "node, edge", (event: EventObject) => {
        const target = event.target;
        const position = event.renderedPosition;
        const left = Math.max(8, Math.min(position.x + 14, element.clientWidth - 260));
        const top = Math.max(8, Math.min(position.y + 14, element.clientHeight - 160));
        if (target.isNode()) {
          const node: GraphNode = target.data("record");
          if (event.type === "mouseover") {
            focus.current.hover = node.id;
            applyFocus();
          }
          setTooltip({
            title: node.id, left, top,
            lines: [
              `${ROLES[role.get(node.id)!].label} · ${count(degree.get(node.id) ?? 0)} shown transfers`,
              ...(own.get(node.id) ? [`${count(own.get(node.id)!)} to itself, not drawn`] : []),
              `Bank ${node.bank}`,
              node.risk === null ? "Risk unavailable" : `Risk ${percent(node.risk)}`,
              ...(node.label_touch ? ["Touches known laundering"] : []),
              ...(select.current ? ["Click to show its transfers"] : []),
            ],
          });
        } else {
          const pair: Pair = target.data("record");
          const first = pair.transfers[0];
          const single = pair.transfers.length === 1;
          const times = pair.transfers.map((edge) => edge.ts);
          const paid = pair.transfers.every((edge) => edge.amount !== null)
            ? pair.transfers.reduce((total, edge) => total + (edge.amount ?? 0), 0) : null;
          setTooltip({
            title: single ? `Transfer ${first.id}` : `${count(pair.transfers.length)} transfers`, left, top,
            lines: [
              `${pair.source} → ${pair.target}`,
              single ? `${timestamp(first.ts)} UTC` : `${timestamp(Math.min(...times))} to ${timestamp(Math.max(...times))} UTC`,
              single ? paidLine(first) : paid === null ? "Paid: no USD rate for some" : `Paid ${decimal(paid)} in total`,
              pair.prob === null ? "Score unavailable" : `${single ? "Probability" : "Highest probability"} ${percent(pair.prob)}`,
              ...(pair.transfers.some((edge) => edge.is_laundering !== null)
                ? [single ? (pair.known ? "Known laundering" : "Legitimate") : `${count(pair.known)} known laundering`]
                : []),
            ],
          });
        }
      });
      cy.on("mouseout", "node, edge", (event: EventObject) => {
        if (event.target.isNode()) {
          focus.current.hover = null;
          applyFocus();
        }
        setTooltip(null);
      });
      cy.on("tap", "node", (event: EventObject) => {
        const id: string = event.target.id();
        select.current?.(focus.current.selected === id ? null : id);
      });
      cy.on("pan zoom", () => setTooltip(null));
      cy.on("tap", (event) => {
        if (event.target === cy) {
          setTooltip(null);
          if (focus.current.selected) select.current?.(null);
        }
      });
      observer = new ResizeObserver(() => {
        cy.resize();
        cy.fit(undefined, PADDING);
        sizeCanvas();
      });
      observer.observe(element);
    } catch {
      cancelAnimationFrame(frame);
      graph?.destroy();
      core.current = null;
      queueMicrotask(() => setError(true));
    }

    return () => {
      cancelAnimationFrame(frame);
      cancelAnimationFrame(flowFrame);
      observer?.disconnect();
      graph?.destroy();
      core.current = null;
      refocus.current = () => {};
    };
  }, [nodes, edges, center, flow]);

  useEffect(() => {
    focus.current.selected = selected;
    refocus.current();
  }, [selected]);

  function zoom(factor: number) {
    const graph = core.current;
    if (!graph) return;
    graph.zoom({
      level: Math.min(graph.maxZoom(), Math.max(graph.minZoom(), graph.zoom() * factor)),
      renderedPosition: { x: graph.width() / 2, y: graph.height() / 2 },
    });
  }

  return (
    <>
      <p className="section-note">{summary}</p>
      {!nodes.length ? <Status>No graph nodes are available.</Status> : error ? (
        <Status kind="error">The graph could not be drawn. Use the records below to inspect the data.</Status>
      ) : (
        <>
          <div className="graph-frame">
            <div className="graph-canvas" ref={container} role="img" aria-label={label} />
            <canvas className="graph-flow" ref={overlay} aria-hidden="true" />
            {tooltip && (
              <div className="graph-tooltip" role="tooltip" style={{ left: tooltip.left, top: tooltip.top }}>
                <strong className="mono">{tooltip.title}</strong>
                {tooltip.lines.map((line) => <span className="mono" key={line}>{line}</span>)}
              </div>
            )}
          </div>
          <div className="graph-controls">
            <div className="graph-legend">
              {(Object.keys(ROLES) as Role[]).map((key) => (
                <span key={key}><i className="legend-role" style={{ background: hex(ROLES[key].rgb) }} aria-hidden="true" /> {ROLES[key].label}</span>
              ))}
              <span><i className="legend-score" aria-hidden="true" /> Highest probability, amber to coral</span>
              {flow && <span><i className="legend-loop" aria-hidden="true" /> Box: money goes round these accounts</span>}
              <span className="muted">Size: transfers made · Line width: transfers between the pair</span>
            </div>
            <div className="button-group" role="group" aria-label="Graph zoom">
              <button type="button" onClick={() => zoom(1 / 1.3)}>Zoom out</button>
              <button type="button" onClick={() => zoom(1.3)}>Zoom in</button>
              <button type="button" onClick={() => core.current?.fit(undefined, PADDING)}>Fit graph</button>
            </div>
          </div>
        </>
      )}
    </>
  );
}
