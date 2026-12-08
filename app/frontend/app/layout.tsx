import type { Metadata } from "next";
import localFont from "next/font/local";
import { DashboardShell } from "../components/dashboard-shell";
import { getMetrics } from "../lib/metrics";
import "./globals.css";
import "./dashboard.css";

const sans = localFont({
  src: [
    { path: "../node_modules/@fontsource/inter/files/inter-latin-400-normal.woff2", weight: "400" },
    { path: "../node_modules/@fontsource/inter/files/inter-latin-500-normal.woff2", weight: "500" },
    { path: "../node_modules/@fontsource/inter/files/inter-latin-600-normal.woff2", weight: "600" },
  ],
  variable: "--font-sans",
  display: "swap",
});
const mono = localFont({
  src: [
    { path: "../node_modules/@fontsource/geist-mono/files/geist-mono-latin-400-normal.woff2", weight: "400" },
    { path: "../node_modules/@fontsource/geist-mono/files/geist-mono-latin-600-normal.woff2", weight: "600" },
  ],
  variable: "--font-mono",
  display: "swap",
  adjustFontFallback: false,
});

export const metadata: Metadata = {
  title: { default: "MuleNet", template: "%s · MuleNet" },
  description: "Analyst dashboard for AMLworld HI-Small transaction scores, account risk and detected rings.",
};

export default async function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  const result = await getMetrics();
  const metrics = result.ok ? result.data : null;
  return (
    <html lang="en" className={`${sans.variable} ${mono.variable}`}>
      <body>
        <a className="skip-link" href="#main">Skip to content</a>
        <DashboardShell metrics={metrics} start={metrics?.test_start_ts ?? null} end={metrics?.test_end_ts ?? null}>
          {children}
        </DashboardShell>
      </body>
    </html>
  );
}
