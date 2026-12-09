FastAPI read-only API over the Parquet files in `MULENET_ARTIFACTS` (default `artifacts/fixtures`), using DuckDB.
Routes, all under `/api`: `health`, `metrics`, `overview/series`, `overview/histogram`, `overview/patterns`, `activity`,
`search`, `transactions`, `transactions/{edge_id}`, `accounts`, `accounts/{acct_key}`, `rings` and `rings/{ring_id}`.
Settings are listed in [app/README.md](../README.md).
