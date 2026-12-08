"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";

const sections = [
  ["/", "Overview"],
  ["/alerts", "Alerts"],
  ["/accounts", "Accounts"],
  ["/rings", "Rings"],
  ["/model", "Model card"],
] as const;

export function Navigation({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  return (
    <aside className="rail glow-panel light-cobalt">
      <div className="brand">
        <span className="brand-mark" aria-hidden="true"><i /><i /><i /></span>
        <span>MuleNet</span>
      </div>
      <nav aria-label="Main navigation">
        {sections.map(([href, label]) => {
          const active = pathname === href || (href !== "/" && pathname.startsWith(`${href}/`));
          return <Link key={href} href={href} aria-current={active ? "page" : undefined}>{label}</Link>;
        })}
      </nav>
      {children}
    </aside>
  );
}
