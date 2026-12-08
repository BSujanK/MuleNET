# Codex task: build `ml/post`, the training-output to dashboard-artifacts pipeline

Read `docs/design.md` §3.2, §3.4 and §7 (B3, B4, M2, M5, M6, M7) and `ml/post/contract.py` first. The contract is fixed: do not change `contract.py`, `artifacts/fixtures/` or anything under `app/`.

## Inputs

- **`--runs DIR`.** Any tree containing per-run export folders. Each folder holds `export/edge_scores.parquet` (`edge_id int64, split {val,test}, prob float32, label int8`) and `export/run_metrics.json` (keys in `docs/codex-trainer-task.md` item 1; `model` is `mega_pna` or `multi_pna_eu`).
  - The same `(model, seed)` may appear more than once, from a wall-clock stop followed by a resume. Keep the one with the larger `epochs_run`; on a tie, keep the higher `val_f1`.
- **`--raw FILE`.** `HI-Small_Trans.csv`, the IBM AMLworld raw CSV with about 5.08M rows. The header has two columns both named `Account`: the first is the from account, the second the to account.
- **`--patterns FILE`.** `HI-Small_Patterns.txt`. Each laundering attempt is a block that starts with a `BEGIN LAUNDERING ATTEMPT - <TYPE>[: details]` line, holds raw-format CSV rows, and ends with `END LAUNDERING ATTEMPT`.
- **`--cache DIR`.** The trainer's processed dir, containing:
  - `edge_map.parquet`: `EdgeID int64` and `raw_row int64`, the 0-based data row in the raw CSV;
  - `split_ids.parquet`: `edge_id int64` and `split`.

## Output

`--out DIR`: the six parquet files plus `metrics.json`, exactly as `contract.SCHEMAS` and `METRICS_KEYS` define them. Call `validate_artifacts(out)` at the end and exit non-zero, printing every error, if it returns any.

## Rules

Each rule maps to a design item.

1. **Proof of alignment (B3).** For every run:
   - `label` must equal the raw `Is Laundering` for 100% of rows, joined via `edge_map`.
   - The argmax F1 recomputed from probs, predicting 1 when prob > 0.5 (state it if upstream ties differ), must equal `run_metrics.test_f1` within 1e-6. If upstream reports F1 on a 0–1 scale, compare like with like.
   - Any failure aborts with a message naming the run.
2. **Per-model statistics.**
   - A run is `complete` if `epochs_run == target_epochs`, `truncated` if `stopped_reason == "wall_clock"`, and `partial` otherwise.
   - Headline stats use complete runs only (M2).
   - `f1_argmax` is the test F1 at 0.5 (B4).
   - `f1_tuned` is the test F1 at the threshold that maximises that run's val F1; the threshold comes from val only.
   - F1 values are on a 0–100 scale.
   - Means and stds across complete runs. A std is null with fewer than 2 runs.
   - `preliminary = n_seeds < 3`.
   - `score_seed` is the complete run with the median val F1; its probs become that model's rows in `scores.parquet`.
   - The model's `threshold` is that seed's tuned threshold.
3. **Ensemble.** `mega_pna_ens`: the mean prob over complete `mega_pna` runs, only when there are at least 2. It has `runs: []` and null stds. Its threshold is tuned on the mean val probs.
4. **Default model.** `default_model` is `mega_pna_ens` if it exists, otherwise `mega_pna`, otherwise `multi_pna_eu`. Accounts and rings come from it.
5. **Transactions (M7).**
   - `transactions.parquet` covers all edges.
   - `ts` is the raw timestamp as unix seconds, treating the naive dataset clock as UTC.
   - Strings come from the raw CSV; `split` comes from `split_ids`.
   - `tail_cutoff_ts` is 00:00 of the day after the last day of the contiguous main window. Find it as the first calendar day with fewer than 1% of the median daily row count, after the busiest day. Log the tail row count and its positives.
   - `in_tail = ts >= tail_cutoff_ts`.
   - Also compute `f1_no_tail_argmax` per run on test rows with `in_tail == False`.
6. **Flags.** In `scores`:
   - `flagged = prob >= model threshold`;
   - `flagged_b01` = the top `ceil(0.001 × n_test)` test edges by prob, with ties broken by `edge_id` ascending.
7. **Accounts and rings (M5)**, from the default model on test-window edges:
   - **Accounts:** `acct_key = from_bank + ":" + from_acct` (same for to). Over each account's test edges: `risk_max` (max prob), `risk_mean`, `n_in`, `n_out` and `n_flagged`.
   - **Account labels**, in the test window only: `label_touch` = touches a laundering edge; `label_sender` = sends one. `in_pattern` = appears in any pattern row.
   - **Alerts:** `alerted_1pct` = the top `ceil(0.01 × accounts with test edges)` by `risk_max`, with ties broken by `acct_key`.
   - **Rings:** weakly connected components of at least 3 alerted accounts, over test edges whose both ends are alerted.
   - **Ring fields:** `ring_edges` = those edges. `total_amount_usd` = the sum of `amount_paid` when every edge is paid in "US Dollar", otherwise null.
   - **Matching:** match each ring to the pattern with the largest Jaccard overlap of edge sets (`overlap`), and set `matched_pattern_id` and `matched_type` when overlap > 0.
8. **Patterns.**
   - Parse the blocks and number them in file order as `pattern_id`. `type` is the word after `- ` and before `:`.
   - Join each pattern row to an edge on (timestamp string, from bank, from account, to bank, to account, amount paid string, payment currency).
   - A row that matches 0 or more than 1 edges is counted and logged, not fatal. Report the counts.
9. **Ring recall.** The `rings` block in `metrics.json`:
   - **A:** a pattern is caught if at least 50% of its test-window accounts are `alerted_1pct`.
   - **B:** a pattern is caught if at least 1 of its test-window edges is `flagged_b01` for the default model.
   - Only patterns with at least one test-window edge count (`n_evaluable`).
   - Compute each recipe with and without tail edges.
   - Also report `account_precision_at_1pct`: the share of alerted accounts with `label_touch`. `n_patterns_total` is the count of all parsed patterns.
10. **`published` block:**
    - mega_pna 74.01 ± 1.55, source "MEGA TMLR (arXiv 2412.00241) Table 16";
    - multi_pna_eu 68.16 ± 2.65, source "Multi-GNN AAAI 2024 (arXiv 2306.11586) Table 2".
11. **Manifest.** Write `runs_manifest.json` next to the output, listing every run found, its status, and anything skipped with the reason.

## Constraints

- **Memory.** The laptop may have only 4–6 GB free.
  - Read the raw CSV with pyarrow or duckdb, selecting only the needed columns as narrow types.
  - Never hold more than one copy of the 5M-row table in pandas.
  - Add `duckdb` (already in `.venv`) if it helps.
  - The pipeline must also run on Linux (Kaggle CPU session).
- **Interface.** `python -m ml.post.build --runs ... --raw ... --patterns ... --cache ... --out ...`. Add `ml/__init__.py` and `ml/post/__init__.py` if missing, and keep `ml/post/tests` passing.
- **Tests.** Add `ml/post/tests/test_build.py`. It builds a tiny synthetic raw CSV, patterns file, cache and two seeds of fake runs per model in `tmp_path`, runs the pipeline and asserts `validate_artifacts` is clean. It also includes mutation tests that must fail:
  - a label mismatch;
  - an F1 mismatch;
  - a threshold accidentally taken from test;
  - a shuffled `edge_id`.
- **Verify.** Run `.venv/Scripts/python -m pytest ml/post/tests -q` from the repo root (the `.venv` is at `../MuleNet/.venv` if you are in a worktree). Code style matches `ml/post/contract.py`. No comments that restate code. Nothing personal in files.
- **Git.** Commit with messages ending in a blank line and `Co-Authored-By: Codex <noreply@openai.com>`. If the sandbox blocks git, leave the changes uncommitted and say so.

## Report

Finish with a report covering what was built, the pytest output, the rule decisions you made, and the peak memory measured on the synthetic test.
