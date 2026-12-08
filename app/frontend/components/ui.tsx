"use client";

import type { CSSProperties, ReactNode } from "react";
import Link from "next/link";
import { percent, riskColor, timestamp } from "../lib/format";
import { HeaderControls, useDashboard } from "./dashboard-shell";
import { CopyButton } from "./copy-button";

export function PageHeader({ title, children, actions }: { title: ReactNode; children?: ReactNode; actions?: ReactNode }) {
  const dashboard = useDashboard();
  return (
    <>
      <header className="page-header">
        <div className="page-title">
          <h1>{title}</h1>
          {dashboard?.meta ? <p>{dashboard.meta}</p> : children && <p>{children}</p>}
        </div>
        {dashboard && <HeaderControls />}
      </header>
      {(dashboard?.meta && children || actions) && <div className="page-context">
        {dashboard?.meta && children && <p>{children}</p>}
        {actions}
      </div>}
    </>
  );
}

export function Status({
  kind = "empty", children, retry,
}: { kind?: "empty" | "loading" | "error"; children: ReactNode; retry?: () => void }) {
  return (
    <div className={`status status-${kind}`} role={kind === "error" ? "alert" : "status"}>
      <span>{children}</span>
      {retry && <button type="button" onClick={retry}>Retry</button>}
      {kind === "loading" && <SkeletonRows />}
    </div>
  );
}

export function SkeletonRows({ rows = 6 }: { rows?: number }) {
  return (
    <div className="skeleton-rows" aria-hidden="true">
      {Array.from({ length: rows }, (_, index) => <span key={index}><i /><i /><i /></span>)}
    </div>
  );
}

export function Table({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="table-scroll" tabIndex={0} role="region" aria-label={label}>
      <table aria-label={label}>{children}</table>
    </div>
  );
}

export function TableTimestamp({ value }: { value: number }) {
  const [date, time] = timestamp(value).split(" ");
  return (
    <time className="table-timestamp mono" dateTime={`${date}T${time}Z`}>
      <span>{date}</span>{" "}<span>{time}</span>
    </time>
  );
}

export function Risk({ value }: { value: number | null }) {
  if (value === null) return <span className="muted">—</span>;
  const style = { "--risk-color": riskColor(value), "--risk-width": `${Math.max(0, Math.min(value, 1)) * 100}%` } as CSSProperties;
  return <span className="risk" style={style}><i aria-hidden="true" />{percent(value)}</span>;
}

export function Label({ value }: { value: number }) {
  return value ? <span className="known">Known laundering</span> : <span className="muted">Legitimate</span>;
}

export function AccountLink({ id, copy = false }: { id: string; copy?: boolean }) {
  return <>
    <Link className="mono" href={`/accounts/${encodeURIComponent(id)}`}>{id}</Link>
    {copy && <CopyButton value={id} kind="account" />}
  </>;
}

export function RingLink({ id }: { id: number }) {
  return <Link className="nowrap" href={`/rings/${id}`}>Ring <span className="mono">{id}</span></Link>;
}
