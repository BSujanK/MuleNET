"use client";

import cytoscape, { type Core, type EventObject } from "cytoscape";
import dagre, { type DagreLayoutOptions } from "cytoscape-dagre";
import { useEffect, useRef, useState } from "react";
import { decimal, percent, riskColor, timestamp } from "../lib/format";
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

const directedLayout: DagreLayoutOptions = {
  name: "dagre", rankDir: "LR", rankSep: 135, nodeSep: 48,
  acyclicer: "greedy", padding: 38, fit: false,
};

type Tooltip = { title: string; lines: string[]; left: number; top: number };

export function TransferGraph({
  nodes, edges, label, summary, center,
}: { nodes: GraphNode[]; edges: GraphEdge[]; label: string; summary: string; center?: string }) {
  const container = useRef<HTMLDivElement>(null);
  const core = useRef<Core | null>(null);
  const [tooltip, setTooltip] = useState<Tooltip | null>(null);
  const [error, setError] = useState(false);

  useEffect(() => {
    const element = container.current;
    if (!element || !nodes.length) return;
    let graph: Core | undefined;
    let observer: ResizeObserver | undefined;
    let frame = 0;
    try {
      graph = cytoscape({
        container: element,
        elements: [
          ...nodes.map((node) => ({
            data: { id: node.id, label: node.id, risk: node.risk ?? 0, record: node },
            classes: node.id === center ? "center" : "",
          })),
          ...edges.map((edge) => ({
            data: {
              id: `transfer-${edge.id}`,
              source: edge.source, target: edge.target, color: edge.prob === null ? "#92908d" : riskColor(edge.prob), record: edge,
            },
            classes: edge.is_laundering ? "known-edge" : "",
          })),
        ],
        layout: directedLayout,
        minZoom: 0.12,
        maxZoom: 2.3,
        userZoomingEnabled: false,
        boxSelectionEnabled: false,
        style: [
          {
            selector: "node",
            style: {
              width: "mapData(risk, 0, 1, 19, 43)", height: "mapData(risk, 0, 1, 19, 43)",
              label: "data(label)",
              "font-family": `${getComputedStyle(element).getPropertyValue("--font-mono")}, monospace`,
              "font-size": 11,
              color: "#fbfaf8", "background-color": "#1d162c",
              "border-color": "#c5b2ff", "border-width": 1.5,
              "text-outline-color": "#050505", "text-outline-width": 1.5,
              "text-valign": "bottom", "text-margin-y": 7,
            },
          },
          { selector: "node.center", style: { "border-color": "#fbfaf8", "border-width": 3 } },
          {
            selector: "edge",
            style: {
              width: 2, "line-color": "data(color)", "target-arrow-color": "data(color)",
              "target-arrow-shape": "triangle", "curve-style": "bezier",
            },
          },
          { selector: "edge.known-edge", style: { "line-style": "dashed", width: 3 } },
        ],
      });
      core.current = graph;
      graph.fit(undefined, 38);
      if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
        const cy = graph;
        const sizes = cy.nodes().map((node) => ({ node, size: node.width() }));
        const start = performance.now();
        const reveal = (time: number) => {
          const progress = 1 - (1 - Math.min(1, (time - start) / 500)) ** 4;
          const scale = .72 + .28 * progress;
          cy.batch(() => {
            for (const { node, size } of sizes) {
              if (progress === 1) node.removeStyle("opacity width height");
              else node.style({ opacity: progress, width: size * scale, height: size * scale });
            }
          });
          if (progress < 1) frame = requestAnimationFrame(reveal);
        };
        reveal(start);
      }
      void document.fonts.ready.then(() => {
        if (!graph?.destroyed()) graph?.forceRender();
      });
      graph.on("mouseover tap", "node, edge", (event: EventObject) => {
        const target = event.target;
        const position = event.renderedPosition;
        const left = Math.max(8, Math.min(position.x + 12, element.clientWidth - 250));
        const top = Math.max(8, Math.min(position.y + 12, element.clientHeight - 145));
        if (target.isNode()) {
          const node: GraphNode = target.data("record");
          setTooltip({
            title: node.id, left, top,
            lines: [
              `Bank ${node.bank}`,
              node.risk === null ? "Risk unavailable" : `Risk ${percent(node.risk)}`,
              ...(node.label_touch ? ["Touches known laundering"] : []),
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
      graph.on("mouseout", "node, edge", () => setTooltip(null));
      graph.on("pan zoom", () => setTooltip(null));
      graph.on("tap", (event) => { if (event.target === graph) setTooltip(null); });
      observer = new ResizeObserver(() => {
        graph?.resize();
        graph?.fit(undefined, 38);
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
      observer?.disconnect();
      graph?.destroy();
      core.current = null;
    };
  }, [nodes, edges, center]);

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
        <Status kind="error">The graph could not be drawn. Use the tables below to inspect the data.</Status>
      ) : (
        <>
          <div className="graph-frame">
            <div className="graph-canvas" ref={container} role="img" aria-label={label} />
            {tooltip && (
              <div className="graph-tooltip" role="tooltip" style={{ left: tooltip.left, top: tooltip.top }}>
                <strong className="mono">{tooltip.title}</strong>
                {tooltip.lines.map((line) => <span className="mono" key={line}>{line}</span>)}
              </div>
            )}
          </div>
          <div className="graph-controls">
            <div className="graph-legend">
              <span><i className="legend-node" aria-hidden="true" /> Larger node means higher risk</span>
              <span><i className="legend-score" aria-hidden="true" /> Amber to coral as probability rises</span>
              {edges.some((edge) => edge.is_laundering !== null) && <span><i className="legend-dashed" aria-hidden="true" /> Known laundering</span>}
            </div>
            <div className="button-group" role="group" aria-label="Graph zoom">
              <button type="button" onClick={() => zoom(1 / 1.3)}>Zoom out</button>
              <button type="button" onClick={() => zoom(1.3)}>Zoom in</button>
              <button type="button" onClick={() => core.current?.fit(undefined, 38)}>Fit graph</button>
            </div>
          </div>
        </>
      )}
    </>
  );
}
