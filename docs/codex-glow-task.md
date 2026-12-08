# Codex task: restyle the dashboard in the Glow look

Restyle `app/frontend` so the analyst console looks like the reference: pure black ground, near-black super-rounded panels lit from inside by one soft colour each, Inter and Geist Mono type, white-alpha glass rows and controls, and inverted near-white pills for tooltips and toasts. This is a restyle and a re-layout of what exists. It adds no features, no metrics and no data.

## Fixed

- Do not touch `app/backend/`, `ml/`, `artifacts/` or the API contract. Every number on screen still comes from the API.
- Keep every page, route, filter, sort, pagination, link and graph interaction working. Keep the URL query parameters.
- Never invent data. Show a chart, sparkline or KPI only when it is built from fields the API already returns.
- No new runtime requests outside the app. Fonts are self-hosted, as the IBM Plex fonts are now (`next/font/local`).

## The look

- **Ground and type.**
  - Ground: `#000`.
  - Text: warm white `#fbfaf8`, with labels at 72%, secondary at 58%, meta at 50% and placeholders at 40%.
  - Faces: Inter at 400, 500 and 600 for text, and Geist Mono for numbers, IDs, account keys and amounts.
  - Packages: replace IBM Plex. Check on npm that the `@fontsource` packages for Inter and Geist Mono exist before adding them. If one is missing, use `@fontsource-variable/*`.
  - Numbers use tabular figures.
- **Panel ("card") recipe.**
  - Background `#050505`, border radius 28 px, `isolation: isolate`.
  - Inner light: a dark radial shade over the centre, the light spilling up both sides, and a core rising from the bottom edge.
  - A 1.5 px lit rim, white at the top fading to the panel's hot tint at the bottom, using the mask-composite technique.
  - 14% film grain using an SVG `feTurbulence` overlay.
  - A blurred bloom of the panel's colour below its bottom edge.
  - Reference CSS for this recipe, from the source prompt. Adapt the sizes to each panel:
    ```css
    background:
      radial-gradient(75% 58% at 50% 38%, rgba(5,5,5,.96) 0%, rgba(5,5,5,.6) 60%, transparent 85%),
      radial-gradient(80% 50% at -6% 72%, rgb(var(--E) / calc(.32 * var(--lit))), transparent 60%),
      radial-gradient(80% 50% at 106% 72%, rgb(var(--E) / calc(.32 * var(--lit))), transparent 60%),
      radial-gradient(120% 70% at 50% 112%, rgb(var(--H) / calc(.9 * var(--lit))) 0%, rgb(var(--E) / calc(.82 * var(--lit))) 24%, rgb(var(--D) / calc(.5 * var(--lit))) 44%, transparent 68%),
      #050505;
    ```
  - Lights as edge / hot / deep `r g b` triples, with `--lit` at 0.78 by default:

    | Light | Edge | Hot | Deep |
    |---|---|---|---|
    | cobalt | `96 128 255` | `190 214 255` | `60 40 210` |
    | iris | `138 107 255` | `226 214 255` | `70 40 200` |
    | emerald | `46 224 170` | `200 255 228` | `8 120 110` |
    | coral | `255 98 120` | `255 220 214` | `180 30 70` |
    | ember | `255 138 76` | `255 214 150` | `214 56 40` |
  - Big panels, such as tables and the graph, use a weaker `--lit`, around 0.35–0.45, so the content stays readable. The light must never sit behind text at a contrast that fails AA.
- **What each colour means.** Each colour keeps one meaning on every page:
  - cobalt: the model, its F1 scores and the model page;
  - coral: alerts, flagged transactions and risk;
  - iris: rings;
  - emerald: confirmed or positive figures, such as precision and caught patterns;
  - ember: accounts.
- **Glass.**
  - Inputs, selects, buttons, segmented controls and table rows are white glass: white at 8% with a 12% hairline ring. Rows use 5%, with a 10% hover.
  - Focus is a 1.5 px white line plus a soft 4 px ring.
  - Errors are a red line `#ff4d42` with coral text `#ff6b61`; success is mint `#6ee7a8`.
- **Inverted pills.** Tooltips, toasts and the active segmented-control item are `#fbfaf8` with ink `#0a0a0a`.
- **Risk ramp on dark.** Probabilities use a ramp from amber `#ffb86b` to coral `#ff6278`, shown as text or as a small bar or dot. Check contrast on `#050505`.
- **Ring graph (Cytoscape).**
  - Nodes and edges are restyled for the black ground. Node labels use Geist Mono in warm white.
  - Edge colour uses the risk ramp, and the hover tooltip is an inverted pill.
  - The graph sits in an iris panel.

## Layout, after the reference image

- **Left rail.** A tall glowing panel with cobalt light at low strength, about 200 px wide.
  - The MuleNet wordmark sits at the top, then the nav items. The active item is an inverted pill.
  - A small glass card at the bottom carries facts from `/api/metrics`: the default model name, and "preliminary" when `preliminary` is true.
- **Page header.** A large title (28–32 px, Inter 600, tight tracking), a small meta line under it from data, and controls on the right as glass pills or segmented controls.
- **Overview.** A grid of panels.
  - Hero KPIs: a large numeral (44–56 px) in Geist Mono or Inter 600 with a small caption, from the existing metrics: model F1 against the published figure, flagged counts, alerted accounts, rings and ring recall.
  - A gauge-style figure, like the "72%" in the reference, only for a true ratio, such as ring recall or the alert-precision figure.
  - Keep every number the current overview shows.
- **List pages** (alerts, accounts, rings). One big panel per table.
  - Rows are glass rows, 36–40 px high, with mono numerals and the risk ramp.
  - Filters sit in glass pills above the table. Pagination stays.
- **Detail pages** (account, ring). Panels for the facts and a panel for the graph.
- **Spacing and density.** 16–20 px gutters between panels and panel padding of 20–24 px. It must still read as a dense analyst console at 1440 px and 1024 px wide.

## Quality bar

- No purple-to-pink gradient text, no emoji, no uppercase letter-spaced labels and no pulsing elements. The glow lives only in the panel recipe; avoid "AI dashboard" filler.
- WCAG AA contrast for all text, visible keyboard focus everywhere, and `prefers-reduced-motion` respected. The only motion is hover and focus transitions of 150 ms or less.
- Responsive: 1440 and 1024 px are the targets. Below 900 px the rail collapses to a top bar and panels stack.

## Verify

- From the repo root, run `node scripts/verify.mjs`. It must print `verify: all checks passed`. The venv is at `../MuleNet/.venv`.
  - Update frontend tests only where they assert class names or markup that changed. Never weaken what a test checks.
- Visual check:
  - Run the backend on port 8100, with `MULENET_ARTIFACTS=../MuleNet-logs/post-calib/artifacts` (real-size data) and `MULENET_FRONTEND_ORIGIN=http://localhost:3100`.
  - Run the frontend on port 3100, with `NEXT_PUBLIC_API_BASE=http://127.0.0.1:8100`.
  - Ports 3000 and 8000 are in use by the user's own instance: do not stop it.
  - Using Playwright, take screenshots of every page at 1440×900 and 1024×768 into `../MuleNet-logs/glow-shots/`.
  - Check for zero console errors and run an axe AA scan.
  - Fix what you see before reporting.
- Git: the sandbox may block commits. If it does, leave the changes uncommitted and say so. Nothing personal goes in any file.

## Report

Report what changed, file by file in short, the verify output, the screenshot paths, the axe result, and anything you could not do.
