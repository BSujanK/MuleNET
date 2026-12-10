"use client";

import cytoscape, { type Core, type EdgeSingular, type EventObject, type LayoutOptions } from "cytoscape";
import dagre from "cytoscape-dagre";
import { useEffect, useRef, useState } from "react";
import { decimal, percent, timestamp } from "../lib/format";
import type { RingEdge, RingNode } from "../lib/types";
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
const IRIS: Rgb = [138, 107, 255];
const CORAL: Rgb = [255, 98, 120];
const AMBER: Rgb = [255, 184, 107];
const GREY: Rgb = [146, 144, 141];

const clamp01 = (value: number) => Math.max(0, Math.min(1, value));
const mix = (a: Rgb, b: Rgb, t: number): Rgb => a.map((v, i) => Math.round(v + (b[i] - v) * clamp01(t))) as Rgb;
const hex = (rgb: Rgb) => `#${rgb.map((v) => v.toString(16).padStart(2, "0")).join("")}`;
const lighten = (rgb: Rgb, t: number) => mix(rgb, [255, 255, 255], t);
const darken = (rgb: Rgb, t: number) => mix(rgb, [8, 6, 14], t);

/** Node colour: iris for low risk, coral for high risk. */
export const nodeRgb = (risk: number | null): Rgb => (risk === null ? GREY : mix(IRIS, CORAL, risk));
/** Edge colour: amber to coral as the transfer's probability rises, as elsewhere in the app. */
export const edgeRgb = (prob: number | null): Rgb => (prob === null ? GREY : mix(AMBER, CORAL, prob));

/** Large graphs read better with a force layout; small ones keep the left-to-right flow. */
const FLOW_LIMIT = 18;

function layoutFor(count: number): LayoutOptions {
  if (count <= FLOW_LIMIT) {
    return { name: "dagre", rankDir: "LR", rankSep: 135, nodeSep: 48, acyclicer: "greedy", padding: 38, fit: false } as LayoutOptions;
  }
  return {
    name: "cose", animate: false, randomize: false, fit: false, padding: 30,
    nodeRepulsion: () => 14000, idealEdgeLength: () => 64, edgeElasticity: () => 90,
    nodeOverlap: 12, gravity: 0.9, numIter: 1600, componentSpacing: 60,
  } as LayoutOptions;
}

type Point = { x: number; y: number };
type Flow = { edge: EdgeSingular; rgb: Rgb; period: number; phase: number; known: boolean };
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
  nodes, edges, label, summary, center, selected = null, onSelect,
}: {
  nodes: GraphNode[]; edges: GraphEdge[]; label: string; summary: string; center?: string;
  selected?: string | null; onSelect?: (id: string | null) => void;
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
    let visibility: IntersectionObserver | undefined;
    let frame = 0;
    let flowFrame = 0;
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    try {
      const ring = Math.max(120, nodes.length * 9);
      graph = cytoscape({
        container: element,
        elements: [
          ...nodes.map((node, index) => {
            const angle = (2 * Math.PI * index) / nodes.length;
            return {
              data: { id: node.id, label: node.id, risk: node.risk ?? 0, record: node },
              position: { x: Math.cos(angle) * ring, y: Math.sin(angle) * ring },
              classes: [node.id === center ? "center" : "", node.label_touch ? "touch" : ""].join(" ").trim(),
            };
          }),
          ...edges.map((edge) => ({
            data: { id: `transfer-${edge.id}`, source: edge.source, target: edge.target, record: edge },
            classes: edge.is_laundering ? "known-edge" : "",
          })),
        ],
        layout: layoutFor(nodes.length),
        minZoom: 0.12,
        maxZoom: 2.6,
        userZoomingEnabled: false,
        boxSelectionEnabled: false,
        style: [
          {
            selector: "node",
            style: {
              width: "mapData(risk, 0, 1, 14, 38)", height: "mapData(risk, 0, 1, 14, 38)",
              label: "data(label)",
              "font-family": `${getComputedStyle(element).getPropertyValue("--font-mono")}, monospace`,
              "font-size": 10, "min-zoomed-font-size": 9,
              color: "#fbfaf8", "text-outline-color": "#050505", "text-outline-width": 2,
              "text-valign": "bottom", "text-margin-y": 6,
              "background-fill": "radial-gradient",
              "border-width": 1.5,
              "underlay-shape": "ellipse", "underlay-padding": 7, "underlay-opacity": 0.22,
              "transition-property": "opacity, underlay-opacity, border-width",
              "transition-duration": 180,
            },
          },
          { selector: "node.touch", style: { "outline-width": 1.5, "outline-color": "#ff6278", "outline-offset": 3, "outline-opacity": 0.9 } },
          { selector: "node.center", style: { "border-color": "#fbfaf8", "border-width": 3 } },
          { selector: "node.focus", style: { "underlay-opacity": 0.5, "underlay-padding": 11, "border-color": "#fbfaf8", "border-width": 2.5, "z-index": 20 } },
          {
            selector: "edge",
            style: {
              width: "mapData(prob, 0, 1, 1.2, 3.2)", "curve-style": "bezier",
              "line-fill": "linear-gradient", "line-opacity": 0.78,
              "target-arrow-shape": "triangle", "arrow-scale": 0.8,
              "transition-property": "opacity, line-opacity", "transition-duration": 180,
            },
          },
          { selector: "edge.known-edge", style: { "line-style": "dashed", "line-dash-pattern": [7, 4] } },
          { selector: "edge.lit", style: { "line-opacity": 1, "z-index": 10 } },
          { selector: ".faded", style: { opacity: 0.12 } },
        ],
      });
      const cy = graph;
      core.current = cy;

      cy.batch(() => {
        cy.nodes().forEach((node) => {
          const record: GraphNode = node.data("record");
          const rgb = nodeRgb(record.risk);
          node.style({
            "background-gradient-stop-colors": `${hex(lighten(rgb, 0.55))} ${hex(rgb)} ${hex(darken(rgb, 0.7))}`,
            "background-gradient-stop-positions": "0% 45% 100%",
            "border-color": hex(lighten(rgb, 0.25)),
            "underlay-color": hex(rgb),
          });
        });
        cy.edges().forEach((edge) => {
          const record: GraphEdge = edge.data("record");
          const from = nodeRgb((edge.source().data("record") as GraphNode).risk);
          const to = edgeRgb(record.prob);
          edge.data("prob", record.prob ?? 0);
          edge.style({
            "line-gradient-stop-colors": `${hex(darken(from, 0.15))} ${hex(to)}`,
            "line-gradient-stop-positions": "0% 100%",
            "target-arrow-color": hex(to),
          });
        });
      });
      if (nodes.length > FLOW_LIMIT) {
        // The force layout comes out roughly round; stretch it toward the frame's shape so it uses the width.
        const box = cy.nodes().boundingBox({});
        const stretch = Math.min(1.8, Math.max(1, (element.clientWidth / element.clientHeight) / (box.w / Math.max(1, box.h))));
        const middle = box.x1 + box.w / 2;
        cy.nodes().positions((node) => ({ x: middle + (node.position("x") - middle) * stretch, y: node.position("y") }));
      }
      cy.fit(undefined, 34);

      const applyFocus = () => {
        const id = focus.current.hover ?? focus.current.selected;
        cy.batch(() => {
          cy.elements().removeClass("faded lit focus");
          if (!id) return;
          const node = cy.getElementById(id);
          if (node.empty()) return;
          const hood = node.closedNeighborhood();
          cy.elements().not(hood).addClass("faded");
          node.addClass("focus");
          node.connectedEdges().addClass("lit");
        });
      };
      refocus.current = applyFocus;
      applyFocus();

      const flows: Flow[] = cy.edges().map((edge, index) => {
        const record: GraphEdge = edge.data("record");
        const prob = record.prob ?? 0;
        return { edge, rgb: edgeRgb(record.prob), period: 3400 - 2000 * prob, phase: (index * 0.6180339) % 1, known: !!record.is_laundering };
      });
      const context = canvas.getContext("2d");
      let visible = true;

      const sizeCanvas = () => {
        const ratio = window.devicePixelRatio || 1;
        canvas.width = Math.round(element.clientWidth * ratio);
        canvas.height = Math.round(element.clientHeight * ratio);
        context?.setTransform(ratio, 0, 0, ratio, 0, 0);
      };
      sizeCanvas();

      const drawFlows = (time: number) => {
        flowFrame = 0;
        if (!context || cy.destroyed()) return;
        context.clearRect(0, 0, element.clientWidth, element.clientHeight);
        const zoom = cy.zoom();
        const pan = cy.pan();
        const toScreen = (p: Point) => ({ x: p.x * zoom + pan.x, y: p.y * zoom + pan.y });
        const id = focus.current.hover ?? focus.current.selected;
        const radius = Math.max(1.4, Math.min(3.2, 2.4 * zoom));
        context.globalCompositeOperation = "lighter";
        for (const flow of flows) {
          if (id && flow.edge.source().id() !== id && flow.edge.target().id() !== id) continue;
          const source = flow.edge.sourceEndpoint();
          const target = flow.edge.targetEndpoint();
          if (!source || !target) continue;
          const controls = (flow.edge.controlPoints() ?? []) as Point[];
          const path = [source, ...controls, target].map(toScreen);
          const t = ((time / flow.period) + flow.phase) % 1;
          const head = pointOnEdge(path, t);
          const tail = pointOnEdge(path, Math.max(0, t - 0.08));
          const [r, g, b] = flow.known ? CORAL : flow.rgb;
          const fade = Math.min(1, t / 0.12, (1 - t) / 0.12);
          const trail = context.createLinearGradient(tail.x, tail.y, head.x, head.y);
          trail.addColorStop(0, `rgb(${r} ${g} ${b} / 0)`);
          trail.addColorStop(1, `rgb(${r} ${g} ${b} / ${0.85 * fade})`);
          context.strokeStyle = trail;
          context.lineWidth = radius * 1.2;
          context.lineCap = "round";
          context.beginPath();
          context.moveTo(tail.x, tail.y);
          context.lineTo(head.x, head.y);
          context.stroke();
          const glow = context.createRadialGradient(head.x, head.y, 0, head.x, head.y, radius * 3.2);
          glow.addColorStop(0, `rgb(255 244 236 / ${fade})`);
          glow.addColorStop(0.3, `rgb(${r} ${g} ${b} / ${0.75 * fade})`);
          glow.addColorStop(1, `rgb(${r} ${g} ${b} / 0)`);
          context.fillStyle = glow;
          context.beginPath();
          context.arc(head.x, head.y, radius * 3.2, 0, Math.PI * 2);
          context.fill();
        }
        context.globalCompositeOperation = "source-over";
        if (!still && visible) flowFrame = requestAnimationFrame(drawFlows);
      };
      const startFlows = () => {
        if (!flowFrame) flowFrame = requestAnimationFrame(drawFlows);
      };

      if (!still) {
        const sizes = cy.nodes().map((node) => ({ node, size: node.width() }));
        const start = performance.now();
        const reveal = (time: number) => {
          const progress = 1 - (1 - Math.min(1, Math.max(0, time - start) / 520)) ** 4;
          const scale = 0.72 + 0.28 * progress;
          cy.batch(() => {
            for (const { node, size } of sizes) {
              if (progress === 1) node.removeStyle("opacity width height");
              else node.style({ opacity: progress, width: size * scale, height: size * scale });
            }
          });
          if (progress < 1) frame = requestAnimationFrame(reveal);
          else startFlows();
        };
        reveal(start);
        visibility = new IntersectionObserver(([entry]) => {
          visible = entry.isIntersecting;
          if (visible) startFlows();
        });
        visibility.observe(element);
      } else {
        cy.on("render", () => startFlows());
        startFlows();
      }

      void document.fonts.ready.then(() => {
        if (!cy.destroyed()) cy.forceRender();
      });
      cy.on("mouseover tap", "node, edge", (event: EventObject) => {
        const target = event.target;
        const position = event.renderedPosition;
        const left = Math.max(8, Math.min(position.x + 12, element.clientWidth - 250));
        const top = Math.max(8, Math.min(position.y + 12, element.clientHeight - 145));
        if (target.isNode()) {
          const node: GraphNode = target.data("record");
          if (event.type === "mouseover") {
            focus.current.hover = node.id;
            applyFocus();
          }
          setTooltip({
            title: node.id, left, top,
            lines: [
              `Bank ${node.bank}`,
              node.risk === null ? "Risk unavailable" : `Risk ${percent(node.risk)}`,
              ...(node.label_touch ? ["Touches known laundering"] : []),
              ...(select.current ? ["Click to show its transfers"] : []),
            ],
          });
        } else {
          const edge: GraphEdge = target.data("record");
          setTooltip({
            title: `Transfer ${edge.id}`, left, top,
            lines: [
              `${edge.source} → ${edge.target}`, `${timestamp(edge.ts)} UTC`,
              paidLine(edge),
              edge.prob === null ? "Score unavailable" : `Probability ${percent(edge.prob)}`,
              ...(edge.is_laundering === null ? [] : [edge.is_laundering ? "Known laundering" : "Legitimate"]),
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
        cy.fit(undefined, 34);
        sizeCanvas();
        startFlows();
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
      visibility?.disconnect();
      graph?.destroy();
      core.current = null;
      refocus.current = () => {};
    };
  }, [nodes, edges, center]);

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
              <span><i className="legend-node" aria-hidden="true" /> Size and colour: account risk</span>
              <span><i className="legend-score" aria-hidden="true" /> Amber to coral as probability rises; light moves the way money moved</span>
              {nodes.some((node) => node.label_touch) && <span><i className="legend-touch" aria-hidden="true" /> Ring: touches known laundering</span>}
              {edges.some((edge) => edge.is_laundering !== null) && <span><i className="legend-dashed" aria-hidden="true" /> Known laundering</span>}
            </div>
            <div className="button-group" role="group" aria-label="Graph zoom">
              <button type="button" onClick={() => zoom(1 / 1.3)}>Zoom out</button>
              <button type="button" onClick={() => zoom(1.3)}>Zoom in</button>
              <button type="button" onClick={() => core.current?.fit(undefined, 34)}>Fit graph</button>
            </div>
          </div>
        </>
      )}
    </>
  );
}
