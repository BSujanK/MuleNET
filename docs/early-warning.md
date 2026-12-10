# Early warning: catching laundering rings while they are small

Status: building, 2026-12-10. Research behind it: a literature review of early and streaming detection of laundering
networks (kept outside the repo); the short version is in §1.

## 1. Why

MuleNet is meant for a bank's own analysts. The aim of this work is to flag a laundering network after its first few
transfers, not after it has finished. The research found no published system that measures how early a ring is
caught, so MuleNet both detects early and measures earliness.

Two facts from this repo shape the design:

- **The GNN scores cannot be an early warning.** The test graph in `ml/megagnn` holds every transfer up to the last
  test day (`e_test = train + val + test` in `MegaGNN/datasets/aml_dataset.py`), and `LinkNeighborLoader` samples
  neighbours with no time filter. A test transfer's score can use transfers made up to nine days later. That is the
  IBM benchmark protocol and stays as the end-of-window view; the early-warning path must be causal.
- **Laundering patterns unfold over days.** In `HI-Small_Patterns.txt` the median pattern runs 74.7 hours from its
  first to its last transfer (quartiles 32.8 and 90.9), with 8 accounts and 6.5 transfers. 86 patterns start inside
  the test window (9–18 Sep); 97 more were already running when it opened and are left-censored.

## 2. What is built

| # | Feature | Where |
|---|---|---|
| F1 | Causal transaction features: per-account velocity over 6 h, 24 h and 72 h windows, fan-in, fan-out, pass-through, delay since the sender or receiver last received money (null when nothing arrived in the previous 72 h), pair history, reciprocal transfers, three-account cycle closure, scatter-gather shared-intermediary counts, amount, payment format and currency. Each transfer's features use only the transfer itself and transfers from earlier minutes (§3). | `ml/early/features.py` |
| F2 | Early-warning model: LightGBM on the features, trained on train days after their first 72 hours (so every window is full), early-stopped on validation days, threshold tuned on validation F1. CPU only. | `ml/early/model.py` |
| F3 | Context rule: a transfer whose score is below the threshold but above a lower one is alerted when either account had a primary alert (score at or above the threshold) in the 72 hours before its minute. Context alerts do not chain. The lower threshold is tuned on validation. | `ml/early/model.py` |
| F4 | Reasons: up to three features with the largest positive contributions (LightGBM `pred_contrib`) for every transfer alerted with the context rule, with a plain-language label. | `ml/early/model.py` |
| F5 | Earliness benchmark: a time-ordered replay that records, for each pattern, when it was first alerted and how much of it had happened by then. | `ml/early/replay.py` |
| F6 | Early rings: connected groups of alerted transfers in the test window, with their growth over time. | `ml/early/rings.py` |
| F7 | Watchlist: personalized PageRank from each early ring's accounts, divided by each account's number of transfers; the ten highest accounts that no alert in the test window touches. | `ml/early/rings.py` |
| F8 | Case management: one case per early ring, with status, notes, analyst feedback and an append-only action log in a local SQLite file. | `app/backend` |
| F9 | Draft report narrative per ring, built from the ring's facts. The analyst edits it before filing. | `app/backend` |
| F10 | Dashboard: an Early warning page with the earliness results and a replay clock, a Cases page with the ring queue, and a case page per ring. The replay lists the rings an analyst would have had at the clock time, ordered by when each became a ring (§5), and labels the matched pattern as hindsight. | `app/frontend` |

Not built, and why: retraining the GNN on time-truncated graphs needs Kaggle GPU time (research rank 4); streaming
per-node memory such as TGN is only needed if hourly re-scoring is too slow (rank 6); the evasion stress test
(rank 7) comes after the replay has a baseline.

## 3. Definitions

**Split.** The same days as the GNNs: train 1–6 Sep, validation 7–8 Sep, test 9–18 Sep, taken from the `split`
column of `transactions.parquet`. The tail is `in_tail` (from 11 Sep 00:00 UTC).

**Same minute.** AMLworld timestamps are whole minutes and do not order the transfers inside a minute. A transfer's
features therefore see the transfer itself and transfers from earlier minutes, never another transfer of the same
minute; the context rule does the same with alerts. `--same-minute` builds the variant whose features see the whole
minute, as an ablation (results in `docs/results.md`); its context rule stays strict.

**Amounts.** USD-equivalent: `amount_paid` times the currency's median `amount_recv / amount_paid` over train-day
transfers received in US dollars. Bitcoin and every other currency in the data have such transfers.

**Hubs.** Accounts with more than 1,000 transfers in the train days. They keep their velocity features but are
left out of the two-hop features, the rings and the watchlist, so one busy account cannot join unrelated groups.

**Scorers.**

| Scorer | Causal | Alert rule |
|---|---|---|
| `early_gbt` | yes | prob ≥ validation threshold |
| `early_ctx` | yes | `early_gbt`, or prob ≥ lower threshold with an `early_gbt` alert on either account in the 72 h before its minute |
| `mega_pna_ens` | no | the GNN ensemble's `flagged` column; scores used the whole test window, so its earliness is an upper bound |

**Cadences.** When an alert reaches an analyst: `realtime` (the transfer's own minute), `hourly` (end of the hour),
`daily` (next 00:00 UTC), `end_of_window` (the last test timestamp, today's batch behaviour). Hourly and daily
delivery never fall after the end of the replay window.

**Criteria.** `edge`: the pattern is detected when one of its own transfers is alerted. `account`: when any alerted
test transfer touches one of the pattern's accounts at or after the pattern's start.

**Per pattern.** Detection time is the first alert time under the cadence. Lead hours are detection time minus the
pattern's first transfer. Transfers, accounts and USD at alert count the pattern's transfers at or before detection.

**Subsets.** `all`: the 86 patterns whose first transfer is in the test window. `no_tail`: those starting before the
tail, counting only alerts and transfers before it.

**Summary per scorer, cadence, criterion and subset.** Patterns, caught, catch rate with a 95% bootstrap interval,
median lead hours with a 95% interval, patterns whose first alert came in the minute of their first transfer
(`caught_at_start`), the median lead hours of the other caught patterns (`median_lead_hours_later`), median share of the pattern's transfers done at detection, median accounts at
detection, USD moved before detection as a share of the caught patterns' total, share caught within 24 h of their
start, and alerts per test day. 1,000 bootstrap resamples, seed 0.

## 4. Artifacts

All in the artifacts folder beside the existing ones, written by `python -m ml.early.build <artifacts>`. It reads
`transactions.parquet`, `patterns.parquet`, `scores.parquet` and `metrics.json` from the same folder.
`--out <dir>` writes the files to another folder instead; with it, `--same-minute` and `--drop <feature,...>` build
the ablations.
They are optional: without them the app works as before and the early routes answer 404 `early_unavailable`.

| File | Columns |
|---|---|
| `early_scores.parquet` | `edge_id` int64, `prob` float32, `flagged` bool, `flagged_ctx` bool (test edges only) |
| `early_reasons.parquet` | `edge_id` int64, `rank` int8 (1–3), `feature` string, `value` float64, `contribution` float32 (alerted test edges) |
| `early_rings.parquet` | `ring_id` int32, `n_accounts` int32, `n_edges` int32, `first_alert_ts` int64, `last_ts` int64, `usd_total` float64, `max_prob` float32, `matched_pattern_id` int32 null, `matched_type` string null, `overlap` float32 null |
| `early_ring_edges.parquet` | `ring_id` int32, `edge_id` int64 |
| `early_watchlist.parquet` | `ring_id` int32, `rank` int16, `acct_key` string, `score` float32, `links` int32, `in_pattern` int8 |
| `earliness.parquet` | `scorer`, `cadence`, `criterion`, `subset` string; `pattern_id` int32, `type` string, `start_ts` int64, `end_ts` int64, `n_transfers` int32, `n_accounts` int32, `usd_total` float64, `caught` bool, `detect_ts` int64 null, `lead_hours` float64 null, `transfers_at_alert` int32 null, `accounts_at_alert` int32 null, `usd_at_alert` float64 null |
| `early.json` | below |

`early.json`:

```json
{
  "schema_version": 1,
  "model": {"name": "early_gbt", "threshold": 0.0, "threshold_low": 0.0, "val_f1": 0.0, "test_f1": 0.0,
            "test_f1_no_tail": 0.0, "test_f1_ctx": 0.0, "precision": 0.0, "recall": 0.0, "pr_auc": 0.0,
            "n_features": 0, "train_rows": 0, "best_iteration": 0},
  "features": [{"feature": "u_fanout_24h", "label": "Sender's distinct recipients, 24 h", "gain_share": 0.0}],
  "summary": [{"scorer": "early_gbt", "causal": true, "cadence": "realtime", "criterion": "edge", "subset": "all",
               "n_patterns": 0, "caught": 0, "catch_rate": 0.0, "catch_rate_ci": [0.0, 0.0],
               "median_lead_hours": 0.0, "median_lead_ci": [0.0, 0.0], "caught_at_start": 0,
               "median_lead_hours_later": 0.0, "median_transfer_share": 0.0,
               "median_accounts_at_alert": 0.0, "usd_before_share": 0.0, "caught_within_24h": 0.0,
               "alerts_per_day": 0.0}],
  "rings": {"n_rings": 0, "matched": 0, "watchlist_precision": 0.0, "watchlist_base_rate": 0.0},
  "window": {"start_ts": 0, "end_ts": 0},
  "tail_cutoff_ts": 0
}
```

`val_f1`, `test_f1`, `test_f1_no_tail` and `test_f1_ctx` are percentages; `precision`, `recall`, `pr_auc` and every
rate or share in `summary` are fractions. The medians, `median_lead_ci` and `median_lead_hours_later` are `null` when
no pattern (or no later pattern) was caught; `catch_rate_ci` is then `[0, 0]`. The build checks its output with
`validate_early` and fails on any error. `--work <dir>` (default `.mulenet/early`) holds its DuckDB file.

## 5. API

Existing routes are unchanged. New routes:

| Route | Returns |
|---|---|
| `GET /api/early/summary` | `early.json` as stored |
| `GET /api/early/patterns?scorer=&cadence=&criterion=&subset=` | earliness rows for one combination, ordered by `start_ts`; defaults `early_ctx`, `hourly`, `edge`, `all` |
| `GET /api/early/timeline?at=<ts>` | `{at, alerts, rings:[{ring_id, n_accounts, n_edges, first_alert_ts, formed_ts, last_ts, usd, max_prob, matched_type}], hourly:[{ts, alerts}]}`: rings are the connected groups of ring-edge alerts with `ts ≤ at` that span at least 3 accounts; `hourly` covers the whole window. `at` defaults to the window end and must lie inside it |
| `GET /api/early/rings?status=&sort=&cursor=&limit=` | page of early rings joined with case status; sort `first_alert` (default, newest first), `usd`, `size`, `risk` |
| `GET /api/early/rings/{ring_id}` | ring, accounts (with role counts), edges (`edge_id, ts, from, to, usd, prob, flagged, flagged_ctx`; `usd` is null without a rate), growth (cumulative accounts and USD by edge time), top 5 ring reasons (ranked by summed contribution over its edges, with the mean contribution and value over the edges citing each, and how many cite it), watchlist, matched pattern, draft narrative, case |
| `GET /api/cases/{ring_id}` | `{ring_id, status, assignee, label, events:[{id, at, analyst, action, status, label, note}]}` |
| `POST /api/cases/{ring_id}/events` | body `{analyst, action, status?, label?, note?}`; appends one event and returns the case with 201 |

The timeline replays what an analyst would have had at `at`, so it does not use the final ring grouping: it groups the
alerts made up to `at` into connected components over their accounts, and keeps components with at least 3 accounts.
`ring_id` is the final ring the component's edges belong to; two groups that a later alert will join share a
`ring_id` and appear as two rows. `formed_ts` is the time of the transfer that first gave the group 3 accounts. When
groups merge, the merged group's `formed_ts` is the earliest `formed_ts` among the parts that had already formed, or
the merge transfer's time if none had. Rows are ordered by `formed_ts` newest first, then `ring_id` and
`first_alert_ts`. `matched_type` is the final ring's known pattern, so it comes from labels and is hindsight.

Case rules: `analyst` 1–64 characters; `action` is `status`, `assign`, `note` or `feedback`; `status` is one of `new`,
`investigating`, `escalated`, `closed_confirmed`, `closed_false_positive`; `label` is `confirmed` or
`false_positive`; `note` up to 2,000 characters. `analyst` and `note` are stripped of surrounding whitespace before the
length check, so a blank value is rejected, and they may not contain control characters (a `note` may contain newlines
and tabs). Each action carries only its own field: `status` needs `status` and nothing else, `feedback` needs `label`
and nothing else, `note` and `assign` need `note` and nothing else. Anything else is a 400, so one event can never
change a case in a way its action does not name. Events are never updated or deleted. The case file is
`MULENET_CASES` (default `.mulenet/cases.sqlite` under the repo, gitignored); artifacts stay read-only. Only the case
route accepts POST; every other non-GET request still answers 405, except that the
`Content-Length` checks below run first on any POST. CORS allows GET and POST from the frontend origin.

Ring ids are renumbered on every rebuild, so events are stored under a ring key: the first 16 hex characters of the
SHA-256 of the ring's `edge_id`s, sorted and joined with commas, computed from `early_ring_edges` at startup. The API
keeps using ring ids in paths and responses. A case therefore survives a rebuild only for a ring with exactly the same
edges; a ring that gained or lost an edge starts a new case. A case file written before ring keys existed (a
`case_events` table without a `ring_key` column) is refused, not migrated; move it aside to start a new history.

The API answers only to the `Host` values in `MULENET_ALLOWED_HOSTS` (comma-separated, default `127.0.0.1,localhost`),
which stops a web page from reaching it through DNS rebinding; any other host gets 400. A POST body over 16 KiB gets 413
before it is parsed, a POST without a `Content-Length` header gets 411,
and one whose `Content-Length` is not a number gets 400. If the case file cannot be opened at startup
(an unwritable path or a refused old file), the app logs the error and keeps serving; `GET /api/cases/{ring_id}`,
`POST /api/cases/{ring_id}/events`, `GET /api/early/rings` and `GET /api/early/rings/{ring_id}`, which include case
state, answer 503 with the error code `cases_unavailable`, and every other route works.

## 6. Checks

- Causality: appending later transfers to the input leaves every earlier transfer's features unchanged (unit test on
  a synthetic graph).
- Replay arithmetic: a hand-built pattern gives the expected lead hours, transfer and USD counts for every cadence.
- The early-warning model's test F1 is reported beside the GNNs, with and without the tail, and is not tuned on test.
- Every earliness claim compares scorers on the same patterns, cadence and criterion.
