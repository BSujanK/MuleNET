"use client";

import Link from "next/link";
import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type PointerEvent } from "react";
import { count, decimal, modelName, percent, timestamp } from "../lib/format";
import { getOverview, type OverviewResult } from "../lib/overview-api";
import type { Metrics, OverviewPatterns, OverviewSeries, ProbabilityBin, ScoredTransaction } from "../lib/types";
import { useDashboard } from "./dashboard-shell";
import { SkeletonRows, Status } from "./ui";

const dollars = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 });
const compactDollars = new Intl.NumberFormat("en-US", {
  style: "currency", currency: "USD", notation: "compact", maximumFractionDigits: 2,
});
const wholePercent = new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 0 }).format;
const wholeCount = (value: number) => count(Math.round(value));
const axisDate = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", timeZone: "UTC" });
const axisTime = new Intl.DateTimeFormat("en-US", { hour: "2-digit", hourCycle: "h23", timeZone: "UTC" });
const usd = (value: number) => dollars.format(value);
const motionQuery = "(prefers-reduced-motion: reduce)";
const ease = "cubic-bezier(.22,1,.36,1)";

function AnimatedValue({ value, format, duration = 700, delay = 0 }: {
  value: number; format: (value: number) => string; duration?: number; delay?: number;
}) {
  const [transition, setTransition] = useState({ value, from: null as number | null });
  if (transition.value !== value) setTransition({ value, from: transition.value });
  const counter = useRef<HTMLSpanElement>(null);
  const final = format(value);
  const previous = transition.from === null ? "" : format(transition.from);

  useEffect(() => {
    if (transition.from !== null) return;
    const node = counter.current;
    if (!node) return;
    if (matchMedia(motionQuery).matches) {
      node.textContent = format(value);
      return;
    }
    let frame: number;
    const starts = performance.now() + delay;
    function render(time: number) {
      const progress = Math.min(1, Math.max(0, (time - starts) / duration));
      const eased = 1 - (1 - progress) ** 4;
      node!.textContent = format(value * eased);
      if (progress < 1) frame = requestAnimationFrame(render);
    }
    frame = requestAnimationFrame(render);
    return () => cancelAnimationFrame(frame);
  }, [delay, duration, format, transition.from, value]);

  return (
    <span className="animated-value">
      <span className="sr-only">{final}</span>
      <span className="number-final" aria-hidden="true">{final}</span>
      {transition.from === null
        ? <span className="number-motion" aria-hidden="true" ref={counter}>{format(0)}</span>
        : <span className="number-motion" aria-hidden="true" key={final}>
          {Array.from(final, (char, index) => {
            const old = previous.at(index - final.length);
            return char === old || !/\d/.test(char) ? char : (
              <span className="rolling-digit" key={index}>
                <span>{old && /\d/.test(old) ? old : " "}</span><span>{char}</span>
              </span>
            );
          })}
        </span>}
    </span>
  );
}

const chartWidth = 600;
const chartHeight = 124;
const chartBaseline = 119;
type Point = [number, number];

function linePath(points: Point[]) {
  return points.map(([x, y], index) => {
    if (index === 0) return `M ${x} ${y}`;
    const [px, py] = points[index - 1];
    const dx = (x - px) * 0.36;
    return `C ${px + dx} ${py} ${x - dx} ${y} ${x} ${y}`;
  }).join(" ");
}

type SeriesShape = { primary: Point[]; secondary: Point[] };

function seriesPaths({ primary, secondary }: SeriesShape) {
  const path = linePath(primary);
  const [lastX, lastY] = primary[primary.length - 1];
  return {
    primary: path,
    secondary: linePath(secondary),
    area: `${path} L ${lastX} ${chartHeight} L 7 ${chartHeight} Z`,
    end: `translate(${lastX} ${lastY})`,
  };
}

function TransferSeries({ data }: { data: OverviewSeries }) {
  const rows = data.items;
  const max = rows.reduce((largest, row) => Math.max(largest, row.flagged, row.laundering), 1);
  const points = (key: "flagged" | "laundering"): Point[] => rows.map((row, index) => [
    7 + index * (chartWidth - 14) / Math.max(1, rows.length - 1),
    chartBaseline - row[key] / max * (chartBaseline - 12),
  ]);
  const shape: SeriesShape = { primary: points("flagged"), secondary: points("laundering") };
  const shown = useRef<SeriesShape | null>(null);
  const primaryRef = useRef<SVGPathElement>(null);
  const secondaryRef = useRef<SVGPathElement>(null);
  const areaRef = useRef<SVGPathElement>(null);
  const endRef = useRef<SVGGElement>(null);
  const [scrub, setScrub] = useState<number | null>(null);

  // Morph from the shape on screen to the new one, so a model switch reshapes the chart instead of redrawing it.
  useLayoutEffect(() => {
    if (!rows.length) return;
    const from = shown.current;
    const write = (next: SeriesShape) => {
      const paths = seriesPaths(next);
      primaryRef.current?.setAttribute("d", paths.primary);
      secondaryRef.current?.setAttribute("d", paths.secondary);
      areaRef.current?.setAttribute("d", paths.area);
      endRef.current?.setAttribute("transform", paths.end);
    };
    if (!from || from.primary.length !== shape.primary.length || matchMedia(motionQuery).matches) {
      shown.current = shape;
      return;
    }
    const mix = (a: Point[], b: Point[], t: number): Point[] => b.map(([x, y], i) => [x, a[i][1] + (y - a[i][1]) * t]);
    let frame: number;
    const starts = performance.now();
    function render(time: number) {
      const progress = Math.min(1, (time - starts) / 650);
      const t = 1 - (1 - progress) ** 4;
      shown.current = { primary: mix(from!.primary, shape.primary, t), secondary: mix(from!.secondary, shape.secondary, t) };
      write(shown.current);
      if (progress < 1) frame = requestAnimationFrame(render);
    }
    render(starts);
    frame = requestAnimationFrame(render);
    return () => cancelAnimationFrame(frame);
    // The shape is derived from data; rerunning on data alone keeps the morph from restarting on hover renders.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [data]);

  if (!rows.length) return <p className="overview-empty">No test transfers.</p>;
  const paths = seriesPaths(shape);
  const ticks = Array.from({ length: Math.min(7, rows.length) }, (_, index) =>
    rows[Math.round(index * (rows.length - 1) / Math.max(1, Math.min(7, rows.length) - 1))],
  );
  const scrubRow = scrub === null ? null : rows[scrub];
  const scrubX = scrub === null ? 0 : shape.primary[scrub][0] / chartWidth * 100;
  const scrubY = scrub === null ? 0 : shape.primary[scrub][1] / chartHeight * 100;
  function track(event: PointerEvent<SVGSVGElement>) {
    const box = event.currentTarget.getBoundingClientRect();
    const x = (event.clientX - box.left) / box.width * chartWidth;
    setScrub(Math.max(0, Math.min(rows.length - 1, Math.round((x - 7) / (chartWidth - 14) * (rows.length - 1)))));
  }
  return (
    <figure className="transfer-series">
      <div className="series-frame">
        <svg className="series-plot" viewBox={`0 0 ${chartWidth} ${chartHeight}`} preserveAspectRatio="none"
          role="img" aria-label="Hourly transfers in UTC. White line shows flagged transfers, dim blue line shows known laundering."
          onPointerMove={track} onPointerLeave={() => setScrub(null)}>
          <defs>
            <linearGradient id="series-gradient" x2="0" y2="1" gradientUnits="objectBoundingBox">
              <stop stopColor="#6291ff" stopOpacity=".62" /><stop offset="100%" stopColor="#567cff" stopOpacity="0" />
            </linearGradient>
          </defs>
          <path ref={areaRef} className="series-area" d={paths.area} fill="url(#series-gradient)" />
          <path ref={secondaryRef} className="series-line series-secondary" d={paths.secondary} pathLength="1" />
          <path ref={primaryRef} className="series-line series-primary" d={paths.primary} pathLength="1" />
          <g ref={endRef} transform={paths.end}>
            <g className="series-end">
              <circle className="series-halo" r="6" />
              <circle r="3.2" fill="white" />
            </g>
          </g>
        </svg>
        {scrubRow && <div className="series-scrub" aria-hidden="true"
          style={{ "--x": `${scrubX}%`, "--y": `${scrubY}%`, "--flip": scrubX > 70 ? 1 : 0 } as CSSProperties}>
          <i className="series-guide" /><i className="series-dot" />
          <span className="series-tip">
            <time>{axisDate.format(scrubRow.ts * 1000)} · {axisTime.format(scrubRow.ts * 1000)}:00</time>
            <b>{count(scrubRow.flagged)}</b> flagged · <b>{count(scrubRow.laundering)}</b> laundering
          </span>
        </div>}
      </div>
      <figcaption className="series-axis">
        <span className="sr-only">Time in UTC</span>
        {ticks.map(({ ts }) => {
          const date = new Date(ts * 1000);
          return <time key={ts} dateTime={date.toISOString()} title={`${timestamp(ts)} UTC`}>
            {axisDate.format(date)} · {axisTime.format(date)}
          </time>;
        })}
      </figcaption>
    </figure>
  );
}

function RingGauge({ metrics }: { metrics: Metrics }) {
  const recall = metrics.rings.A;
  const gauge = { "--gauge-offset": 1 - recall.value } as CSSProperties;
  return (
    <>
      <div className="ring-gauge">
        <svg viewBox="0 0 190 107" aria-hidden="true">
          <defs><linearGradient id="gauge-gradient">
            <stop stopColor="#1bd4a5" /><stop offset="100%" stopColor="#a1ffdf" />
          </linearGradient></defs>
          <path className="gauge-track" d="M 15 92 A 80 80 0 0 1 175 92" />
          <path className="gauge-fill" d="M 15 92 A 80 80 0 0 1 175 92" pathLength="1" style={gauge} />
        </svg>
        <div className="gauge-caption">
          <div className="gauge-value"><AnimatedValue value={recall.value} format={wholePercent} duration={1200} delay={60} /></div>
          <p>{count(recall.n_caught)} caught of {count(recall.n_evaluable)} evaluable</p>
        </div>
      </div>
      <div className="gauge-tiles">
        <div><strong>{percent(metrics.rings.B.value)}</strong><span>Recipe B</span></div>
        <div><strong>{percent(metrics.rings.account_precision_at_1pct)}</strong><span>Account precision at 1%</span></div>
      </div>
    </>
  );
}

function Histogram({ bins }: { bins: ProbabilityBin[] }) {
  const max = Math.max(1, ...bins.map((bin) => bin.count));
  const probability = (value: number) => `${Number((value * 100).toFixed(2))}%`;
  return (
    <ul className="histogram" aria-label="Flagged transfers by probability">
      {bins.map((bin, index) => {
        const range = `${probability(bin.start)} to ${probability(bin.end)}: ${count(bin.count)} flagged transfers`;
        return (
          <li key={bin.start} aria-label={range} title={range}
            style={{ "--fill": bin.count / max, "--i": index } as CSSProperties}>
            <span className="histogram-track"><i /><b className="histogram-count" aria-hidden="true">{count(bin.count)}</b></span>
            <span className="histogram-label" aria-hidden="true">{bin.start.toFixed(2)}</span>
          </li>
        );
      })}
    </ul>
  );
}

function PatternRows({ data }: { data: OverviewPatterns }) {
  const matched = data.items.filter((row) => row.matched_type !== null);
  const unmatched = data.items.find((row) => row.matched_type === null);
  const rows = [...matched.slice(0, 4), ...(unmatched ? [unmatched] : [])];
  if (!rows.length) return <p className="overview-empty">No detected rings.</p>;
  const max = Math.max(...rows.map((row) => row.count));
  return (
    <ul className="pattern-rows" aria-label="Rings by pattern type">
      {rows.map((row, index) => (
        <li key={row.matched_type ?? "unmatched"} style={{ "--fill": row.count / max, "--i": index } as CSSProperties}>
          <div><span>{row.matched_type ?? "Unmatched"}</span><strong>{count(row.count)}</strong></div>
          <span className="pattern-track" aria-hidden="true"><i /></span>
        </li>
      ))}
    </ul>
  );
}

function relativeTime(seconds: number) {
  if (seconds < 60) return `${seconds}s ago`;
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m ago`;
  if (seconds < 86400) return `${Math.floor(seconds / 3600)}h ago`;
  return `${Math.floor(seconds / 86400)}d ago`;
}

const transferCurrency: Record<string, string> = {
  "US Dollar": "USD", Euro: "EUR", "Swiss Franc": "CHF", Yen: "JPY", "UK Pound": "GBP",
  "Australian Dollar": "AUD", "Canadian Dollar": "CAD", "Mexican Peso": "MXN", Rupee: "INR",
  "Saudi Riyal": "SAR", Yuan: "CNY", Ruble: "RUB", "Brazil Real": "BRL", "Shekel": "ILS",
};

function shortAccount(bank: string, account: string) {
  return account.length > 5 ? `${bank}:…${account.slice(-5)}` : `${bank}:${account}`;
}

function TransferRow({ row, end, exiting = false }: { row: ScoredTransaction; end: number; exiting?: boolean }) {
  const from = `${row.from_bank}:${row.from_acct}`;
  const to = `${row.to_bank}:${row.to_acct}`;
  const currency = transferCurrency[row.pay_cur];
  const amount = currency ? new Intl.NumberFormat("en-US", {
    style: "currency", currency, maximumFractionDigits: 0,
  }).format(row.amount_paid) : `${count(Math.round(row.amount_paid))} ${row.pay_cur}`;
  const time = relativeTime(Math.max(0, end - row.ts));
  const summary = `${from} → ${to} · ${row.pay_format} · ${time} · ${row.is_laundering ? "Known laundering" : `${amount} paid`}`;
  const content = <>
    <span className="avatar" aria-hidden="true">{row.from_acct.slice(0, 2).toUpperCase()}</span>
    <strong className="activity-from">{shortAccount(row.from_bank, row.from_acct)}</strong>
    <span className={row.is_laundering ? "activity-known" : "activity-amount"}>{row.is_laundering ? "Known" : amount}</span>
    <small className="activity-copy">→ {shortAccount(row.to_bank, row.to_acct)} · {row.pay_format} · {time}</small>
  </>;
  return exiting ? <div className="activity-row activity-exit" aria-hidden="true">{content}</div> : (
    <li>
      <Link className="activity-row" href={`/transactions/${row.edge_id}`} title={summary}>
        {content}
      </Link>
    </li>
  );
}

function ActivityReplay({ rows, end, loading }: { rows: ScoredTransaction[]; end: number; loading: boolean }) {
  const [step, setStep] = useState(0);
  const [hovered, setHovered] = useState(false);
  const [focused, setFocused] = useState(false);
  const [paused, setPaused] = useState(false);
  const list = useRef<HTMLUListElement>(null);
  const active = rows.length > 1 && !hovered && !focused && !paused && !loading;
  useEffect(() => {
    if (!active) return;
    const media = matchMedia(motionQuery);
    let timer: ReturnType<typeof setInterval> | undefined;
    function schedule() {
      clearInterval(timer);
      if (!media.matches) timer = setInterval(() => setStep((current) => current + 1), 4000);
    }
    schedule();
    media.addEventListener("change", schedule);
    return () => { clearInterval(timer); media.removeEventListener("change", schedule); };
  }, [active]);

  useLayoutEffect(() => {
    if (!step || matchMedia(motionQuery).matches) return;
    const animations = Array.from(list.current?.children ?? []).map((row, index) => row.animate(
      index === 0 ? [{ transform: "translateY(-12px)", opacity: 0 }, { transform: "translateY(0)", opacity: 1 }]
        : [{ transform: "translateY(calc(-100% - var(--activity-gap)))" }, { transform: "translateY(0)" }],
      { duration: 440, easing: ease },
    ));
    return () => animations.forEach((animation) => animation.cancel());
  }, [step]);

  const size = Math.min(rows.length, 8);
  const at = (offset: number) => rows[(offset - step % rows.length + rows.length) % rows.length];
  return (
    <section className="glow-panel light-coral overview-panel activity-panel" aria-labelledby="activity-title"
      onMouseEnter={() => setHovered(true)} onMouseLeave={() => setHovered(false)}
      onFocus={() => setFocused(true)}
      onBlur={(event) => { if (!event.currentTarget.contains(event.relatedTarget)) setFocused(false); }}>
      <div className="activity-heading">
        <h2 id="activity-title">Alerts</h2>
        <button type="button" className="replay-pill" aria-pressed={paused} aria-label="Pause replay"
          disabled={rows.length < 2} onClick={() => setPaused(!paused)}>
          <i aria-hidden="true" />{paused ? "Paused" : "Replay"}
        </button>
      </div>
      {size ? <>
        <ul className="activity-list" ref={list}>
          {Array.from({ length: size }, (_, index) => {
            const row = at(index);
            return <TransferRow key={row.edge_id} row={row} end={end} />;
          })}
        </ul>
        {step > 0 && <TransferRow key={step} row={at(size)} end={end} exiting />}
      </> : <p className="overview-empty">No flagged test transfers.</p>}
    </section>
  );
}

// Panels follow the pointer with a soft light; Ring recall also tilts toward it, like a card held up to a lamp.
function followPointer(event: PointerEvent<HTMLDivElement>, last: { current: HTMLElement | null }) {
  const panel = (event.target as Element).closest<HTMLElement>(".overview-panel");
  if (last.current && last.current !== panel) settle(last.current);
  last.current = panel;
  if (!panel || event.pointerType !== "mouse") return;
  const box = panel.getBoundingClientRect();
  const x = (event.clientX - box.left) / box.width;
  const y = (event.clientY - box.top) / box.height;
  panel.style.setProperty("--mx", `${x * 100}%`);
  panel.style.setProperty("--my", `${y * 100}%`);
  if (panel.classList.contains("recall-panel") && !matchMedia(motionQuery).matches) {
    panel.style.setProperty("--ry", `${(x - .5) * 9}deg`);
    panel.style.setProperty("--rx", `${(.5 - y) * 7}deg`);
  }
}

function settle(panel: HTMLElement) {
  panel.style.setProperty("--rx", "0deg");
  panel.style.setProperty("--ry", "0deg");
}

export function OverviewPanels({ metrics, initial }: { metrics: Metrics; initial: OverviewResult }) {
  const dashboard = useDashboard();
  const model = dashboard?.model || metrics.default_model;
  const confirmModel = dashboard?.confirmModel;
  const [loaded, setLoaded] = useState({ model: metrics.default_model, result: initial, attempt: 0 });
  const [attempt, setAttempt] = useState(0);
  const loading = model !== loaded.model || attempt !== loaded.attempt;

  useEffect(() => {
    if (!loading) return;
    const controller = new AbortController();
    void getOverview(model, controller.signal).then((result) => {
      if (!controller.signal.aborted) setLoaded({ model, result, attempt });
    });
    return () => controller.abort();
  }, [model, attempt, loading]);

  useEffect(() => {
    if (!loading && loaded.result.ok) confirmModel?.(model);
  }, [confirmModel, loaded.result.ok, loading, model]);

  const lastPanel = useRef<HTMLElement | null>(null);
  const retry = () => setAttempt((value) => value + 1);
  if (!loaded.result.ok && !loading) return <Status kind="error" retry={retry}>{loaded.result.message}</Status>;
  if (!loaded.result.ok) return <Status kind="loading">Loading Overview…</Status>;

  const { series, histogram, patterns, activity } = loaded.result.data;
  const published = metrics.published[loaded.model] ?? (loaded.model === "mega_pna_ens" ? metrics.published.mega_pna : undefined);
  const f1 = metrics.models[loaded.model].f1_argmax_mean;
  const groupCount = patterns.items.filter((row) => row.matched_type !== null).length;
  const artifactModel = modelName(patterns.model);

  return (
    <div className="overview-area" aria-busy={loading}>
      <div className={`overview-grid${loading ? " overview-updating" : ""}`}
        onPointerMove={(event) => followPointer(event, lastPanel)}
        onPointerLeave={() => { if (lastPanel.current) settle(lastPanel.current); lastPanel.current = null; }}>
        <section className="glow-panel light-cobalt overview-panel volume-panel">
          <h2>Flagged volume</h2>
          <div className="overview-number"><AnimatedValue value={series.flagged_amount_usd} format={usd} /></div>
          <div className="overview-meta volume-meta">
            <span className="f1-pill"><AnimatedValue value={f1} format={decimal} /> F1</span>
            {published && <span>vs {decimal(published.f1_mean)} published</span>}
            <span>USD-paid transfers</span>
          </div>
          <TransferSeries data={series} />
        </section>
        <section className="glow-panel light-emerald overview-panel recall-panel" aria-label={`Ring recall, recipe A · ${artifactModel}`}
          title={`Recipe A · ${artifactModel}`}>
          <h2>Ring recall</h2>
          <RingGauge metrics={metrics} />
        </section>
        <ActivityReplay key={loaded.model} rows={activity} end={series.end_ts ?? 0} loading={loading} />
        <section className="glow-panel light-ember overview-panel alerted-panel">
          <h2>Alerted accounts</h2>
          <div className="overview-number"><AnimatedValue value={patterns.alerted_accounts} format={wholeCount} delay={180} /></div>
          <p className="overview-meta" title={artifactModel}>top 1% by risk</p>
          <Histogram bins={histogram} />
        </section>
        <section className="glow-panel light-iris overview-panel patterns-panel">
          <div className="patterns-heading">
            <div>
              <h2>Detected rings</h2>
              <div className="overview-number"><AnimatedValue value={patterns.ring_count} format={wholeCount} delay={240} /></div>
              <p className="overview-meta" title={artifactModel}>across {count(groupCount)} pattern {groupCount === 1 ? "type" : "types"}</p>
            </div>
            <div className="rings-amount">
              <span>In rings</span>
              <strong title={patterns.total_amount_usd === null ? "USD amount unavailable" : usd(patterns.total_amount_usd)}>
                {patterns.total_amount_usd === null ? "—" : compactDollars.format(patterns.total_amount_usd)}
              </strong>
            </div>
          </div>
          <PatternRows data={patterns} />
        </section>
      </div>
      {!loading && loaded.model !== patterns.model && (
        <p className="overview-model-note">Account and ring metrics use the default model, {artifactModel}.</p>
      )}
      {loading && <div className="overview-skeleton" role="status">
        <span className="sr-only">Loading {modelName(model)} Overview…</span>
        <div className="overview-grid" aria-hidden="true">
          {["volume", "recall", "activity", "alerted", "patterns"].map((panel, index) => (
            <div className={`glow-panel light-${["cobalt", "emerald", "coral", "ember", "iris"][index]} overview-panel ${panel}-panel`} key={panel}>
              <SkeletonRows rows={panel === "activity" ? 8 : 3} />
            </div>
          ))}
        </div>
      </div>}
    </div>
  );
}
