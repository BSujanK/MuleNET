Post-processing: `python -m ml.post.build --runs --raw --patterns --cache --out` turns training exports into the
dashboard's artifacts.

Inputs: `--runs`, any tree of run folders holding `export/edge_scores.parquet` and `export/run_metrics.json`;
`--raw`, `HI-Small_Trans.csv`; `--patterns`, `HI-Small_Patterns.txt`; `--cache`, the trainer's `processed_cache`
(its `edge_map.parquet` and `split_ids.parquet` map edge ids to CSV rows and splits).

Output: six Parquet files and `metrics.json` in `--out`, and `runs_manifest.json` beside it, listing every export
found with its status (complete, truncated, partial, or skipped when `run_metrics.json` is missing or invalid) and any
skip reason. Once the runs folder has been read, the manifest is written even if a later stage fails. When two exports
have the same model and seed, as a resumed run and its earlier copy do, the one with more epochs is used (then the
higher validation F1), and the other is marked "superseded".

- `build.py`: the command; stages the output and validates it before replacing `--out`.
- `transactions.py`: joins the raw CSV through the edge map, finds the tail cut-off, and joins the pattern file.
- `runs.py`: checks each export's labels against the CSV and its F1 against the trainer's, chooses each model's
  headline seeds, tunes thresholds on validation, and builds the MEGA-PNA seed average (`mega_pna_ens`).
- `rings.py`: ranks accounts, forms rings from connected alerted accounts, matches each ring to the known pattern with
  the highest edge overlap (Jaccard; ties go to the lower pattern id), and computes ring recall A and B.
  A ring's `total_amount_usd` is set only when all its transfers are paid in US dollars.
- `contract.py`: the artifact schemas, their constants, and `validate_artifacts`, which the build and the API run.
- `make_fixtures.py`: writes the small synthetic set in `artifacts/fixtures`.
