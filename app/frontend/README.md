Next.js App Router dashboard. Pages: Overview, Alerts, Accounts, Rings and Model card, plus detail pages for one
transaction (`/transactions/[id]`), one account (`/accounts/[acct]`) and one ring (`/rings/[id]`).

- The header holds a search box (accounts by key prefix, transactions by exact id; Enter opens the first match) and a
  switch between Multi-PNA+EU, MEGA-PNA and the ensemble. On Overview the switch changes the volume series, the
  histogram and the alert list; rings, alerted accounts and ring recall always come from the default model.
- Alerts filters by model, flag rule (tuned threshold or top 0.1%), minimum probability, payment format and label,
  sorts by probability or time, pages 20 rows at a time, and opens a transaction in a side panel that Esc closes.
- An account page draws its immediate network: at most 12 accounts and 24 transfers, ranked by the default model's
  probability, then by recency.
