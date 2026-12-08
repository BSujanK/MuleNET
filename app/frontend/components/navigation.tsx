"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import type { CSSProperties, ReactNode } from "react";

const sections = [
  ["/", "Overview"],
  ["/alerts", "Alerts"],
  ["/accounts", "Accounts"],
  ["/rings", "Rings"],
  ["/model", "Model card"],
] as const;

export function Navigation({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const active = sections.findIndex(([href]) => pathname === href
    || (href !== "/" && pathname.startsWith(`${href}/`))
    || (href === "/alerts" && pathname.startsWith("/transactions/")));
  return (
    <aside className="rail glow-panel light-iris">
      <div className="brand">
        <span className="brand-mark" aria-hidden="true"><i /><i /><i /></span>
        <span>MuleNet</span>
      </div>
      <nav aria-label="Main navigation" style={{ "--active": Math.max(0, active) } as CSSProperties}>
        <span className="nav-pill" hidden={active < 0} aria-hidden="true" />
        {sections.map(([href, label], index) => (
          <Link key={href} href={href} aria-current={active === index ? "page" : undefined}>{label}</Link>
        ))}
      </nav>
      {children}
    </aside>
  );
}
