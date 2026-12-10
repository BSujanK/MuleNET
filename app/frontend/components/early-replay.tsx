"use client";

import { useEffect, useId, useState } from "react";
import { getApi } from "../lib/api";
import { usd } from "../lib/early";
import { count, timestamp } from "../lib/format";
import type { EarlyTimeline } from "../lib/types";
import { EarlyRingLink } from "./early-common";
import { Status, Table } from "./ui";

const hour = 3600;
const shownRings = 25;
const stripHeight = 40;

function AlertStrip({ hourly, at }: { hourly: EarlyTimeline["hourly"]; at: number }) {
  const peak = Math.max(1, ...hourly.map((bucket) => bucket.alerts));
  const cursor = hourly.length ? Math.min(hourly.length, (at - hourly[0].ts) / hour + 0.5) : 0;
  return (
    <svg className="alert-strip" viewBox={`0 0 ${hourly.length} ${stripHeight}`} preserveAspectRatio="none" role="img"
      aria-label={`Alerts per hour across the test window, with the clock at ${timestamp(at)} UTC`}>
      {hourly.map((bucket, index) => {
        const height = bucket.alerts / peak * (stripHeight - 2);
        return <rect key={bucket.ts} className={bucket.ts <= at ? "strip-bar strip-past" : "strip-bar"}
          x={index + 0.1} y={stripHeight - height} width={0.8} height={height} />;
      })}
      <line className="strip-cursor" x1={cursor} x2={cursor} y1={0} y2={stripHeight} vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

export function EarlyReplay({ start, end }: { start: number; end: number }) {
  const sliderId = useId();
  const [at, setAt] = useState(end);
  const [playing, setPlaying] = useState(false);
  const [timeline, setTimeline] = useState<EarlyTimeline>();
  const [error, setError] = useState<string | null>(null);
  const running = playing && at < end;

  useEffect(() => {
    if (!running) return;
    const timer = setInterval(() => setAt((previous) => Math.min(previous + hour, end)), 400);
    return () => clearInterval(timer);
  }, [running, end]);

  useEffect(() => {
    const controller = new AbortController();
    const timer = setTimeout(() => {
      void getApi("/early/timeline", new URLSearchParams({ at: String(at) }).toString(), controller.signal).then((result) => {
        if (controller.signal.aborted) return;
        if (result.ok) setTimeline(result.data);
        setError(result.ok ? null : result.message);
      });
    }, 200);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [at]);

  function toggle() {
    if (running) {
      setPlaying(false);
      return;
    }
    if (at >= end) setAt(start);
    setPlaying(true);
  }

  const rings = timeline
    ? [...timeline.rings].sort((a, b) => b.formed_ts - a.formed_ts || a.ring_id - b.ring_id || a.first_alert_ts - b.first_alert_ts)
    : [];
  return (
    <section className="glow-panel light-coral panel" aria-labelledby="early-replay">
      <h2 id="early-replay">Replay</h2>
      <p className="section-note">Step through the test window one hour at a time and see what an analyst would have had by then.</p>
      <div className="clock">
        <button type="button" onClick={toggle} aria-pressed={running}>{running ? "Pause" : "Play"}</button>
        <label htmlFor={sliderId} className="sr-only">Replay time</label>
        <input id={sliderId} type="range" min={start} max={end} step={hour} value={at}
          aria-valuetext={`${timestamp(at)} UTC`}
          onChange={(event) => {
            setPlaying(false);
            setAt(Number(event.target.value));
          }} />
        <output className="mono" htmlFor={sliderId}>{timestamp(at)} UTC</output>
      </div>
      {error && <Status kind="error">{error}</Status>}
      {timeline ? (
        <>
          <div className="replay-summary">
            <div>
              <p className="kpi-label">Alerts so far</p>
              <p className="kpi-value">{count(timeline.alerts)}</p>
            </div>
            <div className="strip-frame">
              <AlertStrip hourly={timeline.hourly} at={at} />
              <p className="kpi-note">Alerts per hour, 9–18 Sep. The line marks the clock.</p>
            </div>
          </div>
          <h3>Rings active so far</h3>
          {rings.length ? (
            <>
              {rings.length > shownRings && <p className="section-note">Showing the {shownRings} most recently formed of {count(rings.length)} rings.</p>}
              <Table label="Rings active so far">
                <thead><tr>
                  <th scope="col">Ring</th><th scope="col">Became a ring (UTC)</th>
                  <th scope="col" className="numeric">Accounts so far</th>
                  <th scope="col" className="numeric">Transfers</th><th scope="col" className="numeric">USD so far</th>
                  <th scope="col">Known pattern (hindsight)</th>
                </tr></thead>
                <tbody>{rings.slice(0, shownRings).map((ring) => (
                  <tr key={`${ring.ring_id}-${ring.first_alert_ts}`}>
                    <th scope="row"><EarlyRingLink id={ring.ring_id} /></th>
                    <td className="mono">{timestamp(ring.formed_ts)}</td>
                    <td className="numeric">{count(ring.n_accounts)}</td><td className="numeric">{count(ring.n_edges)}</td>
                    <td className="numeric">{usd(ring.usd)}</td>
                    <td>{ring.matched_type ?? <span className="muted">Unmatched</span>}</td>
                  </tr>
                ))}</tbody>
              </Table>
            </>
          ) : <Status>No ring has formed by this time.</Status>}
        </>
      ) : !error && <Status kind="loading">Loading the replay…</Status>}
    </section>
  );
}
