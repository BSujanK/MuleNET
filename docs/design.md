# MuleNet design: IBM Multi-PNA+EU replica and MEGA-PNA on AMLworld HI-Small, with an analyst dashboard

Status: proposed, 2026-12-07 23:45 IST. Deadline: 2026-12-09 04:00 IST (about 28 h).
Research behind it: `docs/research-report.md`.

## 1. Problem

The user is submitting a deep-learning prototype that replicates IBM Research's AMLworld laundering detection, then improves on it, with a full-stack analyst application. "Working" means three things the user can see:

1. A results table on HI-Small test data. It shows minority-class F1 as mean ± std over at least 3 seeds for IBM's Multi-PNA+EU (replica) and MEGA-PNA (state of the art), beside the published numbers.
2. A dashboard, started with one command, that lists flagged transactions, ranks accounts by risk, and draws detected mule rings as interactive graphs. Every number in it comes from the trained models' saved predictions.
3. Ring-level recall against the dataset's 370 known laundering patterns, reported under both published criteria.

### Constraints

| Constraint | Status |
|---|---|
| Deadline 2026-12-09 04:00 IST; now 2026-12-07 23:10 IST | verified (`Get-Date`) |
| Kaggle T4 x2 sessions: 12 h cap, about 29 GB RAM, about 15 GB VRAM per card, about 30 GPU h/week per account | verified from Kaggle docs via research notes; quota per account unverified |
| More than one Kaggle account per person is banned; accounts and passwords must not be shared | verified, kaggle.com/terms, read 2026-12-07 |
| Up to 4 accounts, each owned and run by a different person | assumed; the user must confirm |
| Number of concurrent GPU sessions per account | assumed 1 |
| MEGA-GNN-TMLR repo (MIT) has configs for both `AML-Small-HI-MEGA-PNA` and `AML-Small-HI-Multi-PNA` (the latter has `edge_updates: True`, `add_ports: True`, `reverse_mp: True`, `add_ego_id: True`), the same day-boundary temporal split, F1 metric, `auto_resume`, checkpoints and an `inference.py` | verified, read from commit 770a891 |
| Upstream environment: Python 3.9, torch 2.2.2 + cu118, PyG wheels, `datatable`, C++ `ports_cpp` extension; Kaggle image is Python 3.13 / torch 2.11 | verified (repo files); Kaggle versions from the notes, not checked live |
| MEGA-PNA config: 400 epochs x 256 iterations x batch 8192, neighbours [100, 100], eval every 4 epochs | verified (config); time per epoch on a T4 unknown |
| Laptop: Windows, CPU only, 16 GB RAM (4.2 GB free now), Python 3.13, Node 24, git, Codex CLI installed | verified |
| `~/.kaggle/kaggle.json` absent | verified; the user must add it for their own account |

## 2. Decisions that are expensive to reverse

**D1. Training codebase.**

| Option | Assessment |
|---|---|
| (a) IBM `Multi-GNN` for the replica plus `MEGA-GNN-TMLR` for MEGA | Most literal, but two pipelines, two splits and two metric codes, so the comparison is not like-for-like |
| (b) `MEGA-GNN-TMLR` for both | One loader, one split, one F1 code. Its Multi-PNA config is IBM's Multi-PNA+EU; the MEGA authors' re-run of it scored 67.35 ± 2.89 against IBM's 68.16 ± 2.65 |
| (c) Write our own | No time to make it faithful |

**Pick: (b)**, vendored into `ml/megagnn/` with LICENSE and NOTICE kept. This would change to (a) if calibration shows Multi-PNA in this codebase scoring far below 64 on validation.

**D2. Environment on Kaggle.**

| Option | Assessment |
|---|---|
| (a) Port to the image's torch 2.11 / Python 3.13 | `datatable` and PyG extension wheels are doubtful there |
| (b) `uv` venv with Python 3.10, torch 2.2.2+cu118 and PyG wheels from `data.pyg.org/whl/torch-2.2.0+cu118.html` | The authors' own pins; costs a few minutes of download per session |
| (c) Docker | Not available on Kaggle |

**Pick: (b).** The fallback is (a) with `datatable` replaced by pandas. Evidence that would change the pick: the uv install fails or takes more than 10 minutes.

**D3. How runs are spread across accounts.**

| Option | Assessment |
|---|---|
| (a) One self-contained notebook per run (code from a private Kaggle dataset shared with the teammates, data attached, outputs in `/kaggle/working`); each owner presses Save & Run All on their own account | Within Kaggle's terms |
| (b) The user's credentials drive all accounts | Breaks Kaggle's terms; rejected |

**Pick: (a).** The user's own account is driven by the Kaggle CLI from the laptop. Teammates send back their output zip, or share the notebook with the user, so it can be pulled with `kaggle kernels output` (unverified for shared private kernels).

**D4. Where app state lives.**

| Option | Assessment |
|---|---|
| (a) Precomputed parquet artifacts behind a read-only API on DuckDB | Fast, offline-safe, reproducible |
| (b) Live GNN inference in the API | Needs a CPU PyG stack on the laptop and the full graph context |
| (c) Postgres | Write path not needed |

**Pick: (a)** as the core. A live "score a time window" endpoint on CPU is a stretch goal (S8).

**D5. Artifact contract.** This is fixed in §3.2. The app and the ML side are built in parallel against it, so changing it later costs both sides.

## 3. Design

### 3.1 Components

| Component | Responsibility |
|---|---|
| `ml/megagnn/` | Vendored MEGA-GNN-TMLR with three patches: export per-edge val/test probabilities at the best-validation epoch; `wandb.use: False` by default; checkpoint every eval to an `out_dir` that can be re-attached to resume |
| `ml/kaggle/make_kernels.py` | Generates one Kaggle kernel folder per run (notebook + `kernel-metadata.json`) from `runs.yaml` |
| `ml/kaggle/bootstrap.sh` | Builds the uv venv, PyG wheels and `ports_cpp`; prints versions; fails fast |
| `ml/runs.yaml` | The run matrix: model, seed, epochs, account owner, wave |
| `ml/post/` | Merges run outputs, picks thresholds on val, builds the seed ensemble, scores accounts, extracts rings, joins Patterns, writes `artifacts/` and `metrics.json` |
| `app/backend/` | FastAPI, read-only, DuckDB over `artifacts/*.parquet` |
| `app/frontend/` | Next.js App Router pages: Overview, Alerts, Accounts, Ring explorer, Model card |
| `artifacts/fixtures/` | A small synthetic artifact set obeying §3.2, so the app is built before training ends |

### 3.2 Interfaces

**Per-run output** (written by the patched trainer to `/kaggle/working/run/`):
- `metrics.json`: `{model, seed, config_sha256, code_version, best_epoch, epochs_run, val_f1, test_f1, test_precision, test_recall, test_pr_auc, train_seconds, gpu_name, torch_version}`
- `edge_scores.parquet`: `edge_id: int64, split: {"val","test"}, prob: float32`, where `prob` is the softmax probability of class 1 at the best-val epoch
- `ckpt/`: upstream checkpoint files
- `train.log`

**Merged artifacts** (`artifacts/`, written by `ml/post`):
- `transactions.parquet`: `edge_id int64 (primary key, = EdgeID of formatted_transactions.csv), ts int64 unix s, from_acct str, from_bank str, to_acct str, to_bank str, amount_paid f64, pay_cur str, amount_recv f64, recv_cur str, pay_format str, is_laundering int8, split str{"train","val","test"}, in_tail bool`
- `scores.parquet`: `edge_id int64, model str{"multi_pna_eu","mega_pna","mega_pna_ens"}, prob f32, flagged bool` (one row per test edge per model)
- `accounts.parquet`: `acct_key str (bank+":"+acct), risk_max f32, risk_mean f32, n_in int32, n_out int32, n_flagged int32, label_touch int8, label_sender int8, in_pattern int8, ring_id int32 nullable`
- `rings.parquet`: `ring_id int32, n_accounts int32, n_edges int32, total_amount_usd f64 nullable, max_risk f32, first_ts int64, last_ts int64, matched_pattern_id int32 nullable, matched_type str nullable, overlap f32`
- `ring_edges.parquet`: `ring_id int32, edge_id int64`
- `patterns.parquet`: `pattern_id int32, type str, edge_id int64`
- `metrics.json`: per model, `{seeds:[...], f1_mean, f1_std, pr_auc_mean, precision_mean, recall_mean, threshold, threshold_source:"val"}`, plus `f1_no_tail`, `ring_recall_A`, `ring_recall_B`, and a `published` block with cited numbers

**HTTP API** (all GET, JSON, cursor pagination `?limit=<=500&cursor=`):
- `/api/health`
- `/api/metrics`
- `/api/transactions?model=&min_prob=&label=&pay_format=&from_ts=&to_ts=`
- `/api/transactions/{edge_id}`
- `/api/accounts?sort=risk_max|n_flagged`
- `/api/accounts/{acct_key}`: returns account, edges and ring
- `/api/rings?sort=max_risk|n_accounts&matched=`
- `/api/rings/{ring_id}`: returns `{ring, nodes:[{id, risk, label_touch, bank}], edges:[{id, source, target, amount, ts, prob, is_laundering}]}`

Errors are `{error: {code, message}}` with 400, 404 or 500.

### 3.3 Data flow

**Main path:**
1. The Kaggle dataset is attached and `bootstrap.sh` runs.
2. Training writes `/kaggle/working/run`, the outputs are collected to `ml/runs/<model>_<seed>/` on the laptop, `ml/post` writes `artifacts/`, and the backend loads `artifacts/` at start-up.
3. The frontend calls the API.

**Failure paths:**
- **Bootstrap fails:** the kernel exits non-zero within 15 minutes, which the monitor sees. Switch to fallback D2(a).
- **12 h cap reached mid-run:** the last checkpoint and the best-so-far `edge_scores.parquet` are already on disk, because they are written at every eval. Resume by attaching the previous output as a dataset with `train.auto_resume True`.
- **A teammate's run is missing or partial:** `ml/post` uses only runs whose `metrics.json` exists. The seed count in the UI comes from the data, never a constant.
- **Artifact schema mismatch:** the backend validates columns at start-up and refuses to start, naming the file and column.
- **Concurrent access:** the API is read-only and DuckDB is opened read-only, so there are no write races.

### 3.4 Invariants (each becomes a test)

1. The train, val and test `edge_id` sets are disjoint, and every test `ts` is ≥ every val `ts`, which is ≥ every train `ts`.
2. Thresholds and ensemble choices use val labels only; `metrics.json` records `threshold_source:"val"`.
3. Every headline number is mean ± std over the seeds actually present, computed by one metric function over the same test split.
4. Ensemble and single-model numbers are reported as separate rows.
5. Results with the post-window tail included and excluded are both reported.
6. Every `edge_id` in `scores`, `ring_edges` and `patterns` exists in `transactions`.
7. Ring metrics use test-window edges only.
8. The API never writes, and a fixture-based test covers every endpoint.

### 3.5 Out of scope

LI and Medium/Large datasets, hyperparameter search, FraudGT, retraining from the UI, authentication and multi-user use, and a public hosted deployment unless the user asks.

## 4. Attack

1. **The environment does not build on Kaggle.** Py3.10 via uv, torch cu118 on the T4 driver, and the `ports_cpp` build are all unverified. This is the first thing tested (S1), on the user's account, before anything else depends on it. Fallback is D2(a).
2. **The T4 is too slow for 400 epochs in about 11 h.** S1 measures seconds per epoch for both models. `max_epoch` is set so a run ends by 11 h, and the deviation from the paper is reported. If needed, the run continues in wave 2 with `auto_resume`. Running two processes on T4 x2 may be CPU-bound on 4 cores, so S1 also measures one process against two.
3. **Fewer seeds than planned arrive** (teammate absent, run killed). The minimum viable outcome is the user's account alone: 2 GPUs x 2 waves = 4 runs, enough for 2 seeds per model. The table shows the actual seed count. Accepted risk: with fewer than 3 seeds, results are labelled preliminary.

## 5. Build order

Times are IST and approximate. P marks steps that can run in parallel.

| Step | Work | Who | Acceptance check |
|---|---|---|---|
| S0 (now, 10 min) | Add `~/.kaggle/kaggle.json`, confirm phone verification, confirm teammates and their usernames, choose GitHub visibility | user | `kaggle datasets list -s ibm-transactions` works |
| S1 (00:00–02:00, riskiest) | `bootstrap.sh` plus a calibration kernel: smoke run on 1% of edges, then 2 epochs each of MEGA-PNA and Multi-PNA at full settings, one and two concurrent processes | Opus inline, `builder` for the patches | Versions printed; `ports_cpp` builds; F1 > 0; seconds per epoch recorded in `docs/calibration.md` |
| S2 (P, 00:00–01:00) | Repo scaffold, artifact contract as pydantic/pyarrow schemas, fixtures generator | `builder` (Sonnet, medium) | `pytest ml/post/tests` schema tests pass on fixtures |
| S3 (P, 01:00–14:00) | Dashboard via agent-duo against fixtures | Claude + Codex (`duo.mjs`) | `--verify "pytest app/backend && npm --prefix app/frontend run build && npm --prefix app/frontend test"`; both sign off |
| S4 (02:00–03:00) | Trainer patches (export, resume, wandb off), `make_kernels.py`, `runs.yaml` | `builder` | 1-epoch run on Kaggle writes `edge_scores.parquet` with val and test rows |
| S5 (03:00) | Launch wave 1. Up to 8 runs: about 4 MEGA-PNA + 4 Multi-PNA+EU seeds, two per account | user's account by CLI; teammates by hand; `monitor` watches | Every run shows falling loss in its first 15 minutes |
| S6 (P, 03:00–14:00) | `ml/post`: thresholds, ensemble, account risk, rings, Patterns join, metrics | `builder` | Invariant tests 1–7 pass on fixtures and on calibration outputs |
| S7 (about 14:30) | Collect wave 1; launch wave 2 (more seeds, or resumes if under-trained) | Opus inline, user | `ml/post` on real runs produces `artifacts/` |
| S8 (stretch) | Live CPU "score a window" endpoint | `builder` | Returns probabilities matching the saved ones within 1e-4 on 100 edges |
| S9 (by 02:00 9 Dec) | Real artifacts in the app, README, `/ship-check`, `reviewer` pass, push | Opus, `reviewer`, `verifier` | Dashboard shows real metrics; all tests green; pushed |

The 02:00–04:00 window is buffer.

## 6. Success criteria (written before any results)

- MEGA-PNA test F1 ≥ 70 mean over ≥ 3 seeds (published 74.01 ± 1.55).
- Multi-PNA+EU ≥ 64 mean (published 68.16 ± 2.65; independent re-run 67.35 ± 2.89).
- MEGA-PNA beats Multi-PNA+EU by more than the larger of the two standard deviations.
- Ring recall B reported for the best model.

## 7. Review resolutions (2026-12-07, from `docs/design-review.md`)

These override earlier sections where they conflict.

**Blockers**
- **B1. Wall-clock guard.** The trainer takes `train.max_wall_hours` (10.5 on Kaggle). It stops before the next epoch would cross the limit, after saving the checkpoint, export and `run_metrics.json` with `stopped_reason`. Best-so-far exports are written at every new best-validation epoch.
- **B2. Run layout.** Each account runs one kernel per wave, with two processes (GPU 0 and GPU 1). Each process uses `out_dir=/kaggle/working/<model>_seed<seed>`, and shared paths are guarded.
- **B3. Edge-id proof.** `edge_scores.parquet` carries `label int8`. `ml/post` checks it against the raw `Is Laundering` on 100% of rows, and recomputes argmax F1 to equal the trainer's `test_f1` within 1e-6. Any mismatch stops `ml/post`.
- **B4. Headline metric.** The headline is argmax F1 per seed, the paper's protocol, so it is comparable to published numbers. F1 at the validation-tuned threshold is reported as a separate row and never compared with published numbers.
- **B5. Data prep.** The upstream dataloader builds `formatted_transactions.csv` and ports from the raw CSV on first use. The patched loader also writes `edge_map.parquet` (EdgeID → raw row index) and `split_ids.parquet` (edge_id, split). The calibration kernel saves that processed cache as output, and it becomes a private Kaggle dataset attached to every training kernel. `ml/post` builds `transactions.parquet` from the raw CSV joined through `edge_map`.
- **B6. Patch test before wave 1.** A smoke kernel runs the vendored, patched code with `iter_per_epoch 8`, `max_epoch 3` and `eval_period 1`. It stops via `max_wall_hours`, resumes, and checks that the export, the label column, F1 equality and the kept `best_epoch` all hold. Wave 1 uses upstream `eval_period` (4).
- **B7. Gates**, recorded in `docs/calibration.md`. E is the number of epochs that fit in 10.5 h including evaluation, measured by calibration.
  - **G1 (environment, decide by 02:30):** if the uv Py3.10 environment fails, port to the image's torch/Python with the pandas fallback. If neither gives F1 > 0, fall back to `gbt_baseline` (M11).
  - **G2 (budget):** if E ≥ 50% of the configured epochs, keep the config. If E is 15–50%, keep it and label the result "truncated". If E < 15%, use neighbours [50, 50] as a disclosed deviation, or move GPUs to Multi-PNA+EU. Each model gets one `target_epochs` in `runs.yaml`.
  - **G3 (two processes per kernel):** only if combined throughput is ≥ 1.3× one process and peak RAM ≤ 24 GB. Otherwise run one process per kernel.
  - **G4 (14:30):** seeds that did not reach `target_epochs` in wave 1 are resumed in wave 2; no new seeds start for that model.

**Majors**
- **M1. Wave cut-offs.** The deliverable is locked on wave-1 artifacts by about 16:00 on 8 Dec. Wave 2 has a hard stop at 00:15 on 9 Dec. Outputs that arrive by 00:45 are merged with one `ml/post` command, and later ones are reported as in progress.
- **M2. Seeds.** The floor is the user's account alone: 1 seed per model, labelled preliminary. The headline includes only seeds with `epochs_run == target_epochs`; others are listed as partial. If a model has no complete seed, its wall-clock-truncated seeds (G2) form the headline instead, and each run keeps its `truncated` status. Models are compared at the same epoch fraction. The §6 criteria are "not evaluable" with fewer than 3 complete seeds.
- **M3. Quota.** Every owner records their remaining GPU hours before S5. Wave size is at most the remaining hours minus 1 h. Seed 0 of both models runs on the user's account.
- **M4. Resume.** The checkpoint holds model, optimiser, scheduler, epoch, best val F1, best epoch and RNG states. A resume copies from `/kaggle/input` into `/kaggle/working` and runs on the same owner's account. `ml/post` keeps the later best-validation result. The smoke kernel tests resume (B6).
- **M5. Ring and account metrics.**
  - Account score is the maximum probability over its test-window edges, from `default_model`. Rings are weakly connected components of at least 3 alerted accounts.
  - Account labels are computed in the test window only. `label_touch` means the account touches a laundering edge; `label_sender` means it sends one.
  - Patterns come from `HI-Small_Patterns.txt` (BEGIN/END blocks), joined to edges on (timestamp, from bank+account, to bank+account, amount paid, currency). Each pattern row must match exactly one edge, otherwise it is logged and counted.
  - **Recipe A** (adapted to the temporal test window): alert the top 1% of accounts. A pattern counts as caught if at least 50% of its test-window accounts are alerted.
  - **Recipe B:** flag the top 0.1% of test edges (`flagged_b01`). A pattern counts as caught if at least one of its test-window edges is flagged. Patterns with no test-window edge are excluded and counted in `n_evaluable`.
  - Also reported: account precision at 1%. Each recipe is reported with and without the tail.
- **M6. Contract v2.**
  - `scores` gets `flagged_b01`; `accounts` gets `alerted_1pct`; the model enum adds `gbt_baseline`.
  - Single-model `scores` use the seed with the median validation F1, recorded as `score_seed`. `mega_pna_ens` is the mean probability over valid seeds, kept only with at least 2 seeds, has no std, and is reported as its own row.
  - Accounts and rings come from `metrics.json.default_model`.
  - The per-run file is named `run_metrics.json`.
  - `metrics.json` holds per-model `runs` lists, `preliminary`, argmax and tuned F1 (mean and std), the no-tail variants, ring A and B blocks, `tail_cutoff_ts`, and `published` with sources.
- **M7. Tail.** `tail_cutoff_ts` is 00:00 of the day after the last day of the contiguous main window, computed from the raw CSV and recorded. `in_tail = ts >= tail_cutoff_ts`. Counts of tail rows and positives are logged.
- **M8. Teammate kernels.**
  - Each teammate copies a notebook generated per owner and wave. It clones the public GitHub repo at a pinned sha, asserts that sha, asserts 2 GPUs and asserts internet access.
  - The owner presses Save & Run All, pastes the first log lines after about 15 minutes, and returns the output zip `<owner>_<wave>.zip` through a shared folder agreed in S0.
  - `ml/post` writes `runs_manifest.json`, which lists missing runs.
- **M9. Published numbers.** Checked against the research notes: MEGA TMLR (arXiv 2412.00241) Table 2 v2 and Table 16 give MEGA-PNA HI-Small 74.01 ± 1.55 and Multi-PNA (MEGA authors' re-run) 67.35 ± 2.89; AAAI Multi-GNN Table 2 gives Multi-PNA+EU 68.16 ± 2.65. "State of the art" in the UI reads "best GNN in the MEGA paper"; FraudGT reports 76.13 (Multi-FraudGT) and is not reproduced.
- **M10. Dashboard scope.** It is kept as specified and runs unattended through agent-duo, off the GPU critical path. The start command is `scripts/dev` (backend and frontend). `/api/rings/{id}` caps nodes at 300 and reports that the cap applied.
- **M11. Fallback.** `gbt_baseline` is in the enum. It is built only if G1 fails.
- **M12. Invariant tests.** Every validator check already has a mutation test. `ml/post` adds tests for a test-chosen threshold, a shuffled edge_id and label mismatch, and runs the invariants on the smoke kernel's real output.
- **M13. Artifact size.** Full artifacts are not committed. They are published as a GitHub Release asset, and `scripts/fetch_artifacts` downloads them. The fixtures remain in git.
