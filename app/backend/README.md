FastAPI read-only API over the Parquet files in `MULENET_ARTIFACTS` (default `artifacts/fixtures`), using DuckDB.
Routes, all under `/api`: `health`, `metrics`, `overview/series`, `overview/histogram`, `overview/patterns`, `activity`,
`search`, `transactions`, `transactions/{edge_id}`, `accounts`, `accounts/{acct_key}`, `rings` and `rings/{ring_id}`.
Settings are listed in [app/README.md](../README.md).

`overview/series` returns hourly flagged and laundering counts, filling empty hours with zeros, and a flagged amount
summed over US-dollar payments only. `overview/histogram` spans probabilities 0.5 to 1 when every flagged
probability is at least 0.5, and 0 to 1 otherwise. `search` returns at most 8 matches: an exact transaction id, then
accounts whose key starts with the query. `overview/patterns` always describes the default model.

The early-warning routes read the files listed in [docs/early-warning.md](../../docs/early-warning.md) section 4 from
the same artifacts folder. They are optional. When any of the six early Parquet files or `early.json` is missing, the
app starts as before and every `early` and `cases` route answers 404 with the error code `early_unavailable`. When the
files are present but do not match `ml/early/contract.py`, startup fails and lists the problems. The routes are
`early/summary`, `early/patterns`, `early/timeline`, `early/rings`, `early/rings/{ring_id}`, `cases/{ring_id}` and
`POST cases/{ring_id}/events`. The design document describes what each returns.

Where the design leaves a choice, the routes do this. An edge's USD amount is its paid amount times its currency's
median recv/paid ratio over transfers received in US dollars, computed once at startup; a currency with no such
transfers has no rate, so its edges have a null `usd` and count as zero in sums. `early/timeline` counts `alerts` over
every alerted edge up to `at` and lists the rings formed by then, newest `formed_ts` first, as described in
[docs/early-warning.md](../../docs/early-warning.md) section 5. In a ring detail, each reason's mean value and mean
contribution are taken over the ring edges that cited it, and reasons are ranked by summed contribution. Edges use the
keys `from` and `to` with the `bank:account` format of the other routes.

Cases are kept in a SQLite file, `MULENET_CASES` (default `.mulenet/cases.sqlite` under the repository, ignored by git).
The file holds one table of events with an automatic id, ring id, ring key, a UTC timestamp set by the server, analyst,
action, status, label and note. The ring key is a hash of the ring's edge ids, so a case follows its ring's edges when
ring ids are renumbered by a rebuild; see [docs/early-warning.md](../../docs/early-warning.md) section 5. Events are
only ever appended: the table has triggers that reject updates and deletes. A case is the fold of its ring's events: its
status and label are the latest ones set, and its assignee is the note of the latest `assign` event. An event carries
only the field its action is about: `status` for a status action, `label` for feedback, and a non-empty `note` for
assign and note; any other combination is a 400, as is a blank or control-character `analyst` or `note`. A successful
POST answers 201 with the updated case. The case route is the only one that accepts POST; every other non-GET request
still answers 405. A POST body over 16 KiB answers 413, and one without `Content-Length` answers 411. The `Host` header
must be listed in `MULENET_ALLOWED_HOSTS`. If the case file cannot be opened, the case routes and the early ring routes
answer 503 with the code `cases_unavailable` and the rest of the API keeps working.
