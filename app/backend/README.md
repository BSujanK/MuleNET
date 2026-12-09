FastAPI read-only API over the Parquet files in `MULENET_ARTIFACTS` (default `artifacts/fixtures`), using DuckDB.
Routes, all under `/api`: `health`, `metrics`, `overview/series`, `overview/histogram`, `overview/patterns`, `activity`,
`search`, `transactions`, `transactions/{edge_id}`, `accounts`, `accounts/{acct_key}`, `rings` and `rings/{ring_id}`.
Settings are listed in [app/README.md](../README.md).

`overview/series` returns hourly flagged and laundering counts, filling empty hours with zeros, and a flagged amount
summed over US-dollar payments only. `overview/histogram` spans probabilities 0.5 to 1 when every flagged
probability is at least 0.5, and 0 to 1 otherwise. `search` returns at most 8 matches: an exact transaction id, then
accounts whose key starts with the query. `overview/patterns` always describes the default model.
