Next.js App Router dashboard. Pages: Overview, Alerts, Early warning, Accounts, Rings, Cases and Model card, plus detail
pages for one transaction (`/transactions/[id]`), one account (`/accounts/[acct]`), one ring (`/rings/[id]`) and one
early-warning case (`/early/[id]`).

- The header holds a search box (accounts by key prefix, transactions by exact id; Enter opens the first match) and a
  switch between Multi-PNA+EU, MEGA-PNA and the ensemble. On Overview the switch changes the volume series, the
  histogram and the alert list; rings, alerted accounts and ring recall always come from the default model.
- Alerts filters by model, flag rule (tuned threshold or top 0.1%), minimum probability, payment format and label,
  sorts by probability or time, pages 20 rows at a time, and opens a transaction in a side panel that Esc closes.
- An account page draws its immediate network: at most 12 accounts and 24 transfers, ranked by the default model's
  probability, then by recency.
- Early warning (`/early`) shows how soon laundering patterns are flagged. Four controls choose the scorer (early
  warning, early warning with the context rule, or the GNN ensemble scored at the end of the window), the alert cadence
  (real time, hourly, daily or end of window), the detection rule (a pattern transfer or a pattern account is alerted)
  and the patterns counted (all of 9–18 Sep, or only those that start before the tail). The headline figures and the
  pattern table follow the controls. The comparison table lists every scorer and cadence for the chosen rule and
  patterns; the GNN rows carry a note that their scores used later transfers, so their earliness is an upper bound.
  The replay clock steps through the test window one hour at a time, or plays on its own, and shows the alerts and the
  rings that exist at that time.
- Cases (`/cases`) lists the early rings with their case status, filtered by status and sorted by first alert, USD moved,
  size or maximum probability. A case page (`/early/[id]`) shows how the ring grew, its transfer graph, the features
  behind its alerts, the watchlist of linked accounts and a draft narrative to review before filing. The case panel
  records the status, assignee, confirmed or false-positive label and notes under the analyst's name, which the browser
  remembers in local storage, and lists the log newest first. The server's validation messages appear beside the form.
- The Model card has an Early-warning model section with the model's F1, precision, recall, PR-AUC, thresholds and ten
  strongest features.
- When the early-warning artifacts have not been built, these pages and the Model card section say so and give the build
  command. The other pages are unaffected.
