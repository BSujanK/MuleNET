import type { CSSProperties, ReactNode } from "react";
import Link from "next/link";
import { percent } from "../lib/format";

export function PageHeader({ title, children }: { title: ReactNode; children?: ReactNode }) {
  return (
    <header className="page-header">
      <h1>{title}</h1>
      {children && <p>{children}</p>}
    </header>
  );
}

export function Status({
  kind = "empty", children, retry,
}: { kind?: "empty" | "loading" | "error"; children: ReactNode; retry?: () => void }) {
  return (
    <div className={`status status-${kind}`} role={kind === "error" ? "alert" : "status"}>
      <span>{children}</span>
      {retry && <button type="button" onClick={retry}>Retry</button>}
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

export function Risk({ value }: { value: number | null }) {
  if (value === null) return <span className="muted">—</span>;
  const color = value >= 0.8 ? "#D1495B" : value >= 0.5 ? "#DF8653" : "#F2C14E";
  const style = { "--risk-color": color, "--risk-width": `${Math.max(0, Math.min(value, 1)) * 100}%` } as CSSProperties;
  return <span className="risk" style={style}><i aria-hidden="true" />{percent(value)}</span>;
}

export function Label({ value }: { value: number }) {
  return value ? <span className="known">Known laundering</span> : <span className="muted">Legitimate</span>;
}

export function AccountLink({ id }: { id: string }) {
  return <Link className="mono" href={`/accounts/${encodeURIComponent(id)}`}>{id}</Link>;
}

export function RingLink({ id }: { id: number }) {
  return <Link href={`/rings/${id}`}>Ring <span className="mono">{id}</span></Link>;
}
