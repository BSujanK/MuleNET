import type { Metadata } from "next";
import localFont from "next/font/local";
import { Suspense } from "react";
import { Navigation } from "../components/navigation";
import { modelName } from "../lib/format";
import { getMetrics } from "../lib/metrics";
import "./globals.css";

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

async function DefaultModel() {
  const result = await getMetrics();
  if (!result.ok) return null;
  const name = result.data.default_model;
  const model = result.data.models[name];
  if (!model) return null;
  return (
    <div className="rail-footer">
      <span>Default model</span>
      <strong>{modelName(name)}</strong>
      {model.preliminary && <span className="badge">Preliminary</span>}
    </div>
  );
}

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" className={`${sans.variable} ${mono.variable}`}>
      <body>
        <a className="skip-link" href="#main">Skip to content</a>
        <div className="shell">
          <Navigation><Suspense><DefaultModel /></Suspense></Navigation>
          <main id="main" className="workspace" tabIndex={-1}>{children}</main>
        </div>
      </body>
    </html>
  );
}
