# Task: MuleNet analyst dashboard (FastAPI + Next.js)

Build the full-stack analyst application described in `docs/design.md` §3.1–§3.4. It serves the predictions of two graph neural networks trained on IBM's AMLworld HI-Small dataset: IBM's Multi-PNA+EU and MEGA-PNA. An investigator uses it to see which transactions are flagged, which accounts look like money mules, and which mule rings were detected, and to judge how far to trust the models.

The real model outputs arrive later in the same file format. Build and test everything against `artifacts/fixtures/` now. The artifact directory is chosen by the env var `MULENET_ARTIFACTS` (default `artifacts/fixtures`). The contract is fixed: `ml/post/contract.py` (`SCHEMAS`, `METRICS_KEYS`, `validate_artifacts`). Do not change it.

## Backend: `app/backend/`

- Python 3.13, FastAPI, DuckDB opened read-only over the parquet files, and pydantic response models. Use the versions pinned in `requirements-dev.txt`, and add nothing else without a reason in the commit message.
- At start-up, run `validate_artifacts`. If it returns errors, refuse to start and name each error. Import it as a package: add `ml/__init__.py` and `ml/post/__init__.py`, and keep `ml/post/tests` passing.
- Endpoints are exactly as in design §3.2:
  - `GET /api/health`
  - `/api/metrics`
  - `/api/transactions` with filters `model`, `min_prob`, `label`, `pay_format`, `from_ts`, `to_ts`
  - `/api/transactions/{edge_id}`
  - `/api/accounts`, with `sort=risk_max|n_flagged`
  - `/api/accounts/{acct_key}`, returning the account plus its edges with scores plus its ring
  - `/api/rings`, with `sort=max_risk|n_accounts` and `matched=true|false`
  - `/api/rings/{ring_id}`, returning `{ring, nodes, edges}` as in §3.2
- Pagination: list endpoints take `limit` (default 50, max 500) and an opaque `cursor`, and return `{items, next_cursor}`. Ordering is stable, with ties broken by primary key.
- Errors: `{error: {code, message}}` with 400 for bad parameters, 404 for unknown ids and 500 otherwise. Never return a stack trace.
- CORS allows only the frontend dev origin, which is configurable.
- `app/backend/tests/`: one test per endpoint against the fixtures, plus tests for pagination (no duplicates, no gaps across pages), the 400 and 404 cases, and start-up refusal on a broken artifact directory. Use FastAPI's TestClient.
- Run with `python -m uvicorn app.backend.main:app --port 8000`.
- **`/api/rings/{ring_id}` node cap.** It returns at most 300 nodes. When it truncates, it includes `"truncated": true` and `"n_nodes_total"`.
- **`/api/transactions` filter.** It also accepts `flagged=threshold|b01`.
- **`/api/accounts` filter.** It also accepts `alerted=true`.
- **`scripts/dev.mjs`.** Add this cross-platform Node script. It starts the backend on port 8000 and the frontend on port 3000 with `NEXT_PUBLIC_API_BASE` set, and stops both on Ctrl+C. Call it as `node scripts/dev.mjs`. This is the one exception to the rule against touching `scripts/`.

## Frontend: `app/frontend/`

- Next.js (App Router, TypeScript, strict mode). The API base URL comes from `NEXT_PUBLIC_API_BASE`. Install the current stable Next.js and read its bundled docs in `node_modules/next/dist/docs/` before writing routing or data-fetching code.
- Scripts: `lint`, `typecheck` (`tsc --noEmit`), `test` (vitest + Testing Library for components with logic: filters, pagination, number formatting), and `build`. Commit `package-lock.json`.
- Pages:
  - `/` **Overview.** It reads `metrics.json` (schema v2; see `METRICS_KEYS` in `ml/post/contract.py`).
    - **Metrics strip, one per model.**
      - The headline is argmax test F1 as mean ± std.
      - Show `n_seeds` and a "preliminary" badge when `preliminary` is true.
      - Show the published F1 with its source beside it.
      - Tuned-threshold F1 is a separate, secondary number. It is never placed next to the published value as if comparable.
    - **Model-comparison table.**
      - Columns: precision, recall, PR-AUC, threshold and its source, F1 without the tail, and the per-run list (seed, epochs_run/target_epochs, status).
      - The ensemble row is labelled "ensemble (mean of N seeds)" and has no ±.
    - **Ring panel.**
      - Show recipe A and recipe B, each with and without the tail, as `n_caught / n_evaluable`, with its criterion text and budget.
      - Show account precision at 1%.
      - State that A and B use different criteria and are not comparable.
    - **Counts.** Show flagged transactions (`flagged_b01` and `flagged`) and detected rings.
    - **Data-driven text.** Name `default_model` as the source for the account and ring views. Seed counts always come from the data.
  - `/alerts`: the flagged-transaction table. Filter by model, minimum probability, payment format and label. Sort by probability or time. Use cursor pagination. A side panel shows transaction detail.
  - `/accounts`: accounts ranked by risk.
  - `/accounts/[acct]`: account detail with its edges table, ring link and a small ego-graph.
  - `/rings`: the detected-ring list, showing size, max risk, time span, matched pattern type and overlap.
  - `/rings/[id]`: a ring explorer using Cytoscape.js (`cytoscape` + `react-cytoscapejs`, or a thin wrapper of your own) with a directed layout (`cose-bilkent` or `dagre`):
    - Node size by risk.
    - Edge colour by model probability on a single-hue ramp.
    - Known laundering edges marked by a dashed or thicker stroke, not by colour alone.
    - A hover tooltip on every node and edge.
    - The matched pattern type and overlap shown above the graph.
  - `/model`: a model card covering:
    - both architectures in two short paragraphs each;
    - the training setup (temporal 60/20/20 split, minority-class F1, number of seeds, threshold chosen on validation);
    - the published comparison numbers with citations (arXiv 2306.11586, arXiv 2412.00241);
    - limitations (synthetic data, HI-Small only, ensemble reported separately).
- Every page needs loading, empty and error states. The app must work with the fixture data at a 1280 px width and stay usable at 1024 px.

### Visual direction (decided; do not substitute)

The look is a dense financial-investigation console, built to be scanned for hours, not to sell.

- **Theme.** Light theme on a warm off-white background (`#FAFAF7`), with near-black text (`#1C1C1A`) and one-pixel hairline borders (`#E4E2DC`). There are no cards with shadows; sections are separated by rules and whitespace.
- **Type.**
  - Body text is IBM Plex Sans; numbers, IDs, amounts and timestamps use IBM Plex Mono with tabular figures. Load both with `next/font`.
  - Base size is 13 px in tables and 14 px in prose.
  - Headings are sentence case. Do not use uppercase tracked labels.
- **Colour.**
  - Brand: one accent, deep teal `#0F5F5C`, used for links, the active nav item and focus rings.
  - Risk: a single amber-to-red ramp (`#F2C14E` → `#D1495B`), used only for model probability and risk.
  - Known-laundering marker: a dark outline, never a third hue.
  - No gradients, glows, emoji, pulsing elements or "AI" badges.
- **Layout.** A left navigation rail 200 px wide with the five sections. The content is max-width fluid, the tables are dense with 32 px rows, and numbers are right-aligned.
- **Accessibility.** Contrast must be AA or better, every control must be reachable by keyboard, and every chart and graph has a text alternative (a summary line above it).

## Split of work (suggested)

One agent owns `app/backend/` plus the `ml/__init__.py` and `ml/post/__init__.py` files. The other owns `app/frontend/`. The frontend agent writes a typed API client from the endpoint list above. Neither agent edits `ml/post/contract.py`, `artifacts/fixtures/`, `docs/` or `scripts/`.

## Done means

- `node scripts/verify.mjs` passes. It runs the Python tests, then npm install, lint, typecheck, test and build.
- Both the backend and the frontend start, and every page renders fixture data with no console errors. Say how this was checked.
- The README section `app/README.md` gives the start commands.
- No `C:\Users\...` paths, emails or secrets in any committed file, because the repo is public.
