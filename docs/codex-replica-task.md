# Codex task: make the dashboard an exact replica of the reference design, with its motion

The user wants the dashboard to be an **exact replica** of their reference image: layout, proportions, effects and motion. The current Glow restyle (commit 32a86f2) is the starting point. It already has the panel recipe, fonts and colours. This task replaces the Overview layout with the reference's, brings the shell (rail and header) to the reference exactly, and adds the motion described below everywhere.

Every number stays real data from the API. Where the reference shows SaaS content (revenue, signups, plans, people), substitute the MuleNet equivalent given below, laid out identically.

## The reference image

The reference is an 847 × 458 screenshot. Multiply its measurements by 1.7 to get the 1440 px layout.

- **Frame and ground.** The ground is pure black. The app sits inset with about 130 px of black margin left and right at 847 px, which is roughly 16% of the width. At 1440 px, centre the app at a max width of about 1100 px, or use the full width minus about 40 px of gutters. Keep the proportions below either way.
- **Left rail** (x 131–207, y 70–428).
  - A tall rounded panel (radius about 14 at 847 px, so about 24 at 1440 px) with a near-black fill, a hairline lit rim, and a soft violet or indigo glow rising from its bottom edge.
  - Top: a small square logo tile, then the wordmark "Tamwick" in bold.
  - Nav items stack below, about 19 px apart at 847 px. The active item is a full-width white pill with black text. The others are white at about 72%.
  - Bottom: a glass card, "Team plan / 14 of 20 seats used", with a thin white progress bar. Under it sits an avatar row: a round dark avatar with initials, a bold name and a grey role.
- **Header** (y 70–100).
  - Left: the title "Overview", bold, about 16 px at 847 px (about 28 px at 1440 px). Under it, a grey meta line: "December 2026 · All workspaces".
  - Right, in a row: a glass pill button with an icon and the label "Blueprint"; a long glass search pill ("Search customers, invoices…"); a segmented control "Week | Month | Year" in a glass capsule, with "Month" active as a white pill; a round avatar with a white ring.
- **Grid.**
  - The main area spans x 218–638 at 847 px, and the Activity column spans x 648–778.
  - Activity spans both rows (y 105–428).
  - Row 1 (y 105–243): Net revenue (x 218–503) and Quarterly goal (x 513–638).
  - Row 2 (y 251–428): New signups (x 218–397) and Active accounts (x 405–638).
  - Gaps are about 8–10 px at 847 px. Panel radius is about 12 at 847 px (about 20 at 1440 px).
- **Net revenue** (cobalt light at the bottom).
  - Small grey label, then a huge numeral "$115,786", then a small glass pill "+8.1%" followed by "vs last month".
  - A smooth line chart across the full width: a bright white main line with a glowing dot at its last point, and a dimmer secondary line. A soft blue area gradient sits under the main line, fading into the panel's light.
  - The x-axis labels (1, 5, 10, 15, 20, 25, 30) are tiny and grey.
- **Quarterly goal** (emerald light).
  - Label, then a thick semicircle gauge (a 180° arc, open at the bottom) with an emerald gradient arc at 72% and an outer glow over a dark track.
  - Inside: a big "72%" and a small grey "$86.4k of $120k".
  - Below: two small glass tiles, "24 / days left" and "+6% / ahead of pace", the second tinted emerald.
- **Activity** (coral light at the bottom).
  - Header "Activity" with a small "Live" pill on the right that has a green dot.
  - Eight glass rows (radius about 6 at 847 px), each holding: a round dark avatar with two-letter initials; a bold name over a grey line such as "upgraded to Team · 2 min ago"; and a bold amount on the right ("+$49"), or a grey "Trial".
- **New signups** (ember / orange light).
  - Label, then the big "2,869", then "this month".
  - Eight vertical bars. Each bar is a full-height dark glass capsule track holding a white capsule fill of varying height, with a soft white glow and a warm ember glow from the panel bottom.
  - Tiny day labels underneath.
- **Active accounts** (iris / indigo light).
  - Label, then the big "2,402", then "across four plans". Top right: a tiny grey "MRR" label above a bold "$28,400".
  - Four rows (Starter 1,204; Team 842; Business 312; Enterprise 44). Each row shows the name on the left and the count on the right, over a full-width dark track with a fill: white for the top row, iris for the second, grey for the rest.
- **Cursor.** The screenshot shows an arrow cursor over "Month". That comes from a demo loop. Do not draw a fake cursor in the app.

## The MuleNet content, in the same places

Everything comes from the API:
- **Rail.**
  - Logo tile plus "MuleNet", with nav items Overview, Alerts, Accounts, Rings and Model card.
  - The bottom card reads "Default model / <name>", with a progress bar showing complete seeds out of runs (for example "3 of 3 seeds complete").
  - The avatar row shows a round "HI" tile with "AMLworld HI-Small" and the grey line "Test window".
- **Header.**
  - The title is the page name. The meta line is built from data, for example "Test window 2022-09-0x – 2022-09-1x · default MEGA-PNA ensemble".
  - "Blueprint" becomes a glass "Model card" button.
  - The search pill finds an account key or a transaction ID (see the endpoints below) and navigates to it.
  - The segmented control is the model switch: Multi-PNA+EU | MEGA-PNA | Ensemble (when it exists). The active option is the default model, and switching it reloads the Overview for that model.
  - The avatar circle shows "MN".
- **Overview panels.**
  - **Net revenue → Flagged volume.** The big numeral is the total USD `amount_paid` of flagged test transactions; use the sum of USD-paid rows only, and say "USD-paid transfers". The pill shows the model's argmax F1 against the published figure (for example "72.7 F1" then "vs 74.01 published"). The line chart shows flagged transfers per hour across the test window (bright line) and known-laundering transfers per hour (dim line), with the glowing end dot.
  - **Quarterly goal → Ring recall.** The gauge shows ring recall, recipe A, as a percentage; below it, "n caught of n evaluable". The two tiles show recipe B recall and account precision at 1%.
  - **Activity → Alerts, as a live replay.** The latest flagged test transactions by time. Each row holds:
    - an avatar with the first two hex characters of the from-account;
    - the name: the from-account key, shortened;
    - the subline: "→ <to-account> · <format> · <relative time>", where the relative time is measured back from the last timestamp in the window;
    - on the right, the amount ("$50,230"), or a grey "Known" when the label is 1.

    The "Live" pill becomes "Replay". Every 4 s the next-later flagged transaction slides in at the top (see Motion), cycling through the last 50.
  - **New signups → Alerted accounts.** The big numeral is the count of alerted accounts, with the subline "top 1% by risk". The eight bars are a histogram of flagged test transactions by probability bin (for example the 0.5–1.0 range in eight equal bins), labelled with the bin starts.
  - **Active accounts → Detected rings.** The big numeral is the ring count, with the subline "across <k> pattern types". Top right: "In rings" above the total USD amount of the rings. The rows count rings by `matched_type`, highest first, with the same white / iris / grey fills. Show up to four rows, plus "Unmatched" if there are any.

## Backend additions (read-only, with tests)

Add these to `app/backend/main.py`, reusing the existing store and its style:
- `GET /api/overview/series?model=&bucket=hour`: flagged and laundering counts per bucket over the test window.
- `GET /api/overview/histogram?model=&bins=8`: flagged test transactions per probability bin.
- `GET /api/overview/patterns?model=`: rings by matched type, with counts and total USD.
- `GET /api/activity?model=&limit=50`: the latest flagged test transactions by `ts` descending.
- `GET /api/search?q=`: up to 8 matches on an `acct_key` prefix or an exact `edge_id`.

Rules for them:
- Same model validation and errors as the existing endpoints.
- Add one test per endpoint in `app/backend/tests`, against the fixtures.
- Do not change `ml/` or the artifact contract.

## Motion

No animation library: use CSS transitions or animations plus the Web Animations API or `requestAnimationFrame`. Every motion has a reduced-motion version that shows the final state at once. Default easing is a quart or quint out; `cubic-bezier(.22,1,.36,1)` is fine. The behaviours carried over from the user's Glow prompt are tagged with their pattern number.

- **Page entrance.** Panels rise 8 px out of a 4 px blur and fade in, staggered 60 ms in reading order, over 500 ms. (Pattern 6, skeleton refresh.)
- **Numerals.** Big numerals count up from 0 over 700 ms. The digits roll vertically when a value changes, for example after a model switch. (Pattern 2, the rolling count.)
- **Line chart.** The line draws left to right over 1.2 s (`stroke-dashoffset`), the area fades in behind it, and the end dot pops at the end with a glow halo. The halo then breathes very slowly (3 s, opacity 0.5–0.9). This is the only continuous motion besides the Replay dot.
- **Gauge.** The arc sweeps from 0 to its value over 1.2 s with the number counting in sync. The emerald glow intensifies as it fills.
- **Bars.** They grow from the bottom, staggered 50 ms each, with a small spring overshoot (press-and-settle like pattern 2's heart).
- **Pattern-type rows.** Their fills slide from left to right, staggered 80 ms.
- **Activity replay.**
  - A new row drops in from −12 px with a fade while the rows below move down (pattern 3's row open and close), and the bottom row fades out.
  - The Replay pill's green dot breathes. Hovering the panel pauses the replay.
- **Segmented control and nav.** The white active pill slides between options over 280 ms instead of jumping. Buttons press to 0.97 and spring back.
- **Search.**
  - Focus brings a white line and a soft 4 px ring, and results drop in.
  - A query with no match shows an inline coral hint, "No account or transaction matches", with a small decaying 4 px shake. (Pattern 1, inline validation.)
- **Copy.** Every account key and transaction ID on detail pages gets a copy button. Clicking it turns the icon into a tick that draws itself and raises an inverted "Copied" tooltip. (Pattern 4.)
- **Data reloads** (filters, pagination, model switch). Rows give way to shimmering skeleton rows, then the new rows rise back in sequence, 8 px out of a 4 px blur. (Pattern 6.)
- **Apply filters.** The button shrinks to a circle with a spinner while loading, then a drawn tick, then returns to its label. (Pattern 5, progress button.)
- **Toast.** Switching the model shows an inverted pill toast, "Showing MEGA-PNA", with a countdown ring, rising in and leaving after 3 s. (Pattern 3's toast, without Undo.)

## The other pages

Alerts, Accounts, Rings, the detail pages and the Model card keep their data and functions. They use the same rail and header, the same panel proportions and radii, glass rows matching the Activity rows, and the motion above (entrance, skeleton reloads, the progress button, copy). The ring graph sits in an iris panel, and its nodes fade and scale in on load.

## Verify

- `node scripts/verify.mjs` must print `verify: all checks passed`. The venv is at `../MuleNet/.venv`. Never weaken a test.
- Run the backend on port 8100 against `artifacts/fixtures` and the frontend on port 3100. Do not touch ports 3000 or 8000.
- With Playwright:
  - Screenshots of every page at 1440×900 and 1024×768, saved to `../MuleNet-logs/replica-shots/`.
  - For the Overview, frames at 0, 300, 800 and 2000 ms after load, to show the entrance and chart motion.
  - A reduced-motion screenshot.
  - Zero console errors, and an axe AA scan.
- Compare your Overview at 1440 against the reference description above, panel by panel, and fix what differs before reporting.
- Git: if the sandbox blocks commits, leave the changes uncommitted and say so. Nothing personal goes in any file.

## Report

Report the files changed, the new endpoints and their tests, the verify output, the screenshot paths, the axe result, and anything you could not do.
