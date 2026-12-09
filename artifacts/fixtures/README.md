Small synthetic artifact set that obeys the artifact contract in ml/post/contract.py, so the app can be built before training finishes. Regenerate with ml/post/make_fixtures.py.

The early-warning files (`early.json` and the `early_*` and `earliness` Parquet files, contract in ml/early/contract.py) are derived from these by ml/post/make_early_fixtures.py. Run make_fixtures.py first, then that script.
