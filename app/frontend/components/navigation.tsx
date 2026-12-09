"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";

const icons = {
  overview: <><rect x="2.5" y="2.5" width="4.5" height="5.5" rx="1.2" /><rect x="9" y="2.5" width="4.5" height="3.5" rx="1.2" /><rect x="2.5" y="10" width="4.5" height="3.5" rx="1.2" /><rect x="9" y="8" width="4.5" height="5.5" rx="1.2" /></>,
  alerts: <><path d="M8 2.5 14 13H2Z" /><path d="M8 6.5v3M8 11.3v.2" /></>,
  accounts: <><circle cx="8" cy="5.5" r="2.6" /><path d="M3 13.5c.6-2.6 2.6-4 5-4s4.4 1.4 5 4" /></>,
  rings: <><circle cx="8" cy="3.5" r="1.6" /><circle cx="3.5" cy="11.5" r="1.6" /><circle cx="12.5" cy="11.5" r="1.6" /><path d="M7.2 4.9 4.3 10m4.5-5.1 2.9 5.1M5.1 11.5h5.8" /></>,
  early: <><circle cx="8" cy="8.5" r="5.5" /><path d="M8 5.5v3l2 1.5M6 1.5h4" /></>,
  cases: <><rect x="2.5" y="4.5" width="11" height="8.5" rx="1.5" /><path d="M6 4.5v-1a1 1 0 0 1 1-1h2a1 1 0 0 1 1 1v1M2.5 8.5h11" /></>,
  model: <><rect x="3" y="3" width="10" height="10" rx="2" /><path d="M6 1v2m4-2v2M6 13v2m4-2v2M1 6h2m-2 4h2m10-4h2m-2 4h2" /></>,
};

const groups = [
  { label: "Monitor", items: [["/", "Overview", icons.overview], ["/alerts", "Alerts", icons.alerts], ["/early", "Early warning", icons.early]] },
  { label: "Investigate", items: [["/accounts", "Accounts", icons.accounts], ["/rings", "Rings", icons.rings], ["/cases", "Cases", icons.cases]] },
  { label: "Model", items: [["/model", "Model card", icons.model]] },
] as const;

function isActive(href: string, pathname: string) {
  return pathname === href
    || (href !== "/" && href !== "/early" && pathname.startsWith(`${href}/`))
    || (href === "/alerts" && pathname.startsWith("/transactions/"))
    || (href === "/cases" && pathname.startsWith("/early/"));
}

export function Navigation({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const nav = useRef<HTMLElement>(null);
  const [pill, setPill] = useState<{ x: number; y: number; w: number; h: number } | null>(null);

  // The pill slides to the active link's measured position, so group labels between links don't break it.
  useLayoutEffect(() => {
    const measure = () => {
      const link = nav.current?.querySelector<HTMLElement>("a[aria-current='page']");
      setPill(link ? { x: link.offsetLeft, y: link.offsetTop, w: link.offsetWidth, h: link.offsetHeight } : null);
    };
    measure();
    window.addEventListener("resize", measure);
    return () => window.removeEventListener("resize", measure);
  }, [pathname]);

  return (
    <aside className="rail glow-panel light-iris">
      <div className="brand">
        <span className="brand-mark" aria-hidden="true"><i /><i /><i /></span>
        <span>MuleNet</span>
      </div>
      <nav ref={nav} aria-label="Main navigation">
        <span className="nav-pill" hidden={!pill} aria-hidden="true"
          style={pill ? {
            "--pill-x": `${pill.x}px`, "--pill-y": `${pill.y}px`, "--pill-w": `${pill.w}px`, "--pill-h": `${pill.h}px`,
          } as CSSProperties : undefined} />
        {groups.map((group) => (
          <div className="nav-group" key={group.label} role="group" aria-labelledby={`nav-${group.label}`}>
            <span className="nav-label" id={`nav-${group.label}`}>{group.label}</span>
            {group.items.map(([href, label, icon]) => (
              <Link key={href} href={href} aria-current={isActive(href, pathname) ? "page" : undefined}>
                <svg aria-hidden="true" viewBox="0 0 16 16">{icon}</svg>
                <span>{label}</span>
              </Link>
            ))}
          </div>
        ))}
      </nav>
      {children}
    </aside>
  );
}
