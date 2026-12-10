# Goldfish Review Report

Status: review of the design draft, 7 Dec 2026, kept as written. The resolutions in [design.md](design.md) §7 and
the as-built notes in §8 decide. Recommendations below that the build did not follow: the B4 threshold grid
(thresholds maximise F1 over every distinct validation probability), per-seed fields and `std_ddof` (B4), a
`failed.json` per run (B2: failures are recorded in `summary.json`), `ci95` on ring recall (M5), a tuned no-tail F1
(M7), positive and tail counts in `metrics.json` (N4, logged only), account Jaccard for overlap (N5: edge Jaccard
is used), and Python 3.9 from the upstream pins (N2: the kernels use 3.10).

**Target:** `C:\Users\sujan\MuleNet\docs\design.md` (lines 1-176)
**Research basis given to every reviewer:** `C:\Users\sujan\MuleNet\docs\research-report.md`
**Date:** 2026-12-07. The deadline is 2026-12-09 04:00 IST and wave 1 launches at about 03:00 IST.

## Reviewer Status

| Reviewer | Status |
| --- | --- |
| `egm-design` (architecture critic, feature-spec standard) | completed |
| `egm-implementation-readiness` (implementation-readiness standard) | completed |
| `egm-zoom-out` (simplicity and scope, zoom-out standard) | completed |
| `egm-codebase-details` (technical accuracy) | completed |

The four reviewers returned 66 raw findings. After deduplication there are 26 below: 7 Blocker, 13 Major and 6 Nit groups.

## How findings are ranked

The team asked for findings ranked by what can go wrong before the deadline:

- **(1) wrong number**: a reported number would be wrong.
- **(2) failed wave**: a training wave would fail.
- **(3) broken demo**: the demo would break.

Items that matter only for a longer-lived project are marked **low priority**.

The project folder holds only `docs/`, a `.venv` (Python 3.13.5) and `.gitignore`. There is no vendored MEGA-GNN-TMLR code yet. So every claim about upstream behaviour (eval cadence, `auto_resume`, `inference.py`, edge ordering, the split, wandb defaults) is the reviewers' expectation, not something they read in code.

## What to settle before wave 1 (about 03:00)

1. Add a wall-clock guard and write outputs at every best-validation epoch (B1).
2. Use one notebook per account per wave, with a separate output folder per process (B2).
3. Add a `y` column to the exported scores and check `edge_id` against the trainer's own F1 (B3).
4. Fix the headline F1 as argmax F1 (B4).
5. Prepare and format the data once, then share it as a dataset (B5).
6. Calibrate with `eval_every=1`, with the patches written and tested on the smoke run (B6).
7. Write down the go/no-go gates for the end of S1 (B7).

Everything else can be fixed after the launch. The exception is the contract fields in M5 and M6, which S2's fixtures are built against from 00:00.

---

## Prioritized Findings (Blockers -> Major -> Nits)

### B1. No wall-clock guard, and the 12 h failure path depends on unverified Kaggle behaviour - Severity: Blocker
* **Reviewer Lens:** `egm-zoom-out`, `egm-implementation-readiness`, `egm-design`, `egm-codebase-details` (all four)
* **Risk:** (2) failed wave
* **Affected Scope:** §3.3 failure paths (L125-126), §4 Attack 2 (L148), §5 S1 (L158)
* **Discrepancy Description:**
  * L125 says that if the 12 h cap hits, "the last checkpoint and the best-so-far `edge_scores.parquet` are already on disk". The research report says the opposite is unknown: "how Kaggle treats output from a timed-out version is unverified", and it advises stopping at about 11 h (research L41).
  * The only control on run length is `max_epoch`, set from a 2-epoch timing. That timing leaves out four costs:
    * evaluation every 4 epochs, on validation and test graphs that grow as edges are added;
    * the bootstrap;
    * data loading;
    * the slowdown when two processes share 4 CPU cores.
  * L126 says `ml/post` uses only runs whose `metrics.json` exists. The per-run `metrics.json` (L90) holds end-of-run fields, so a run cut short is dropped even if its scores survive.
* **Rationale & Recommendation:**
  * Add a deadline guard to the trainer patch. The notebook sets `MULENET_DEADLINE_UNIX` to the kernel start time + 10.5 h. After each epoch, if the next epoch plus an evaluation would pass the deadline, the trainer runs a final evaluation, writes its outputs and exits 0.
  * Write `metrics.json` (with `status: running|complete|time_capped`, `epochs_run`, `best_epoch`) and `edge_scores.parquet` at every best-validation improvement. Write each to a temporary name, then rename it.
  * `ml/post` accepts `time_capped` runs and shows how many epochs ran.
  * `max_epoch` becomes an upper limit only.

### B2. Two runs per account write to one output folder, and the run layout contradicts itself - Severity: Blocker
* **Reviewer Lens:** `egm-implementation-readiness`, `egm-design`
* **Risk:** (2) failed wave and (1) wrong number. Runs overwrite each other, or half of wave 1 queues and never starts.
* **Affected Scope:** Constraints (L22), D3 (L55), §3.1 `make_kernels.py` (L79), §3.2 per-run output (L89), §4 Attack 3 (L149), S5 (L162)
* **Discrepancy Description:**
  * The design says three things that cannot all hold: "One self-contained notebook per run" (L55, L79), "concurrent GPU sessions per account: assumed 1" (L22), and "two per account" (L162, L149).
  * Two runs per account can only work as one notebook running two processes. Both processes write to the fixed path `/kaggle/working/run/` (L89), so each overwrites the other's `metrics.json`, `edge_scores.parquet`, `ckpt/` and `train.log`.
* **Rationale & Recommendation:**
  * Make the unit one kernel per (account, wave).
  * Give `runs.yaml` the fields `account, wave, slot (0|1), model, seed, max_epoch, resume_from`.
  * Start each process with `CUDA_VISIBLE_DEVICES=<slot>` and have it write to `/kaggle/working/<model>_s<seed>/`.
  * The notebook starts both processes in the background, waits for both, and writes a `failed.json` (exit code and log tail) for any process that fails.
  * Seeds are unique across all accounts and both waves.
  * S4's acceptance check adds: two concurrent 1-epoch processes leave two complete, separate folders.

### B3. Nothing checks that exported `edge_id` values point to the right transactions - Severity: Blocker
* **Reviewer Lens:** `egm-codebase-details`, `egm-implementation-readiness`, `egm-design`
* **Risk:** (1) wrong number. Every downstream number and the whole dashboard would be silently wrong.
* **Affected Scope:** §3.2 (L91, L96), §3.4 invariant 6 (L137), S4 (L161)
* **Discrepancy Description:**
  * L96 declares `edge_id = EdgeID of formatted_transactions.csv`. Nothing says how the patch recovers EdgeID from the trainer's internal indices.
  * Expectation: those indices may be changed by timestamp sorting, split index arrays, reverse-edge duplication or MEGA's multi-edge aggregation.
  * `edge_scores.parquet` carries no label.
  * Invariant 6 checks only that each ID exists, so a shuffled mapping passes it, and so does S4's check that the file has val and test rows.
  * A wrong mapping would corrupt thresholds, the ensemble, `f1_no_tail`, account risk, rings and ring recall, while the trainer's own F1 still looks right.
* **Rationale & Recommendation:**
  * The patch exports the dataframe's original `EdgeID` for scored edges only, never tensor positions and never reverse edges.
  * Add `y int8` (the label the trainer saw) to `edge_scores.parquet`.
  * New invariant 9, part of S4's acceptance check and therefore passed before launch:
    * joining on `edge_id` gives `y == transactions.is_laundering` on 100% of rows;
    * `edge_id` is unique within each split;
    * the val and test row counts equal the split counts;
    * argmax F1 recomputed in `ml/post` equals the trainer's `test_f1` to 1e-6.

### B4. The headline F1 is undefined: argmax as published, or a threshold tuned on validation - Severity: Blocker
* **Reviewer Lens:** `egm-zoom-out`, `egm-codebase-details`, `egm-implementation-readiness`, `egm-design` (all four; two rated it Major and two Blocker, raised to Blocker here because S2 fixes the contract at 00:00)
* **Risk:** (1) wrong number. The comparison with 74.01 and 68.16 would not be like-for-like.
* **Affected Scope:** §1 item 1 (L10), §3.2 (L90, L97, L102), §3.4 invariants 2-3 (L133-134), §6 (L172-174)
* **Discrepancy Description:**
  * There are two F1 values: the trainer's `test_f1` (L90) and `ml/post`'s `f1_mean` with `threshold_source:"val"` (L102). Invariant 3 demands "one metric function" but does not name which.
  * A single `threshold` per model cannot describe several seeds, each with its own threshold.
  * Expectation: IBM and MEGA report argmax F1 at the best-validation epoch. A threshold tuned on validation usually raises F1 and does not follow their protocol.
* **Rationale & Recommendation:**
  * Headline row, the one compared with published numbers: argmax F1 per seed (prob ≥ 0.5), computed by `ml/post` from `edge_scores` and cross-checked against the trainer under B3.
  * Secondary row: F1 at a threshold per seed that maximises validation F1 over `np.linspace(0.01, 0.99, 99)`.
  * `metrics.json` fields: `f1_argmax_{mean,std,per_seed}`, `f1_tuned_{mean,std,per_seed}`, `thresholds_per_seed`, `std_ddof: 1`.
  * Write both definitions into §3.2.

### B5. No data-preparation step: nothing produces `formatted_transactions.csv`, ports or the raw string columns - Severity: Blocker
* **Reviewer Lens:** `egm-implementation-readiness`, `egm-zoom-out`, `egm-codebase-details`, `egm-design`
* **Risk:** (2) failed wave, because every run redoes an unmeasured prep inside its 12 h or finds no input; (1) wrong number; (3) broken demo, because the laptop cannot build `transactions.parquet`.
* **Affected Scope:** §3.1 (no prep component), §3.2 `transactions.parquet` (L96), §3.3 main path (L119-120), Constraints laptop (L26), S1-S5 (L158-162)
* **Discrepancy Description:**
  * L119 goes straight from "dataset attached, bootstrap runs" to training.
  * The research prescribes formatting plus port computation once, in a Kaggle CPU session, cached as a private dataset (research L11, L47-48). The design dropped this.
  * The upstream formatter needs `datatable`, which D2 itself calls doubtful.
  * Expectation: `formatted_transactions.csv` holds integer-encoded accounts and currencies. The string columns in L96 (`from_acct`, `pay_cur`, ...) and the Patterns join need the raw CSV lined up with EdgeID.
  * The laptop has 4.2 GB free (L26), which is tight for a pandas join over 5M rows.
* **Rationale & Recommendation:** Add step S1a (00:00-01:00, Kaggle CPU session, no GPU quota), the kernel `ml/kaggle/prep`. It:
  * formats the data once (vendored script in the venv, or a pandas port);
  * computes ports;
  * asserts that the row count equals the raw CSV, counts positives from the file (the research expects 5,177), and keeps raw row order;
  * writes `formatted_transactions.csv` and `transactions.parquet` (raw columns + EdgeID + split + `in_tail`);
  * publishes both as a private dataset shared with teammates.

  Training kernels attach this dataset and never re-format. The laptop downloads `transactions.parquet`. `ml/post` uses DuckDB or polars, not pandas. Prep time goes into `docs/calibration.md`.

### B6. The S1 and S4 acceptance checks cannot pass as written, and the patches are first tested an hour before launch - Severity: Blocker
* **Reviewer Lens:** `egm-codebase-details`, `egm-implementation-readiness`, `egm-zoom-out`
* **Risk:** (2) failed wave. Either the 03:00 launch slips, or wave 1 launches with the export, resume and F1 > 0 paths untested.
* **Affected Scope:** Constraints (L25 "eval every 4 epochs"), §3.1 patches (L78), S1 (L158), S4 (L161), S6 (L163)
* **Discrepancy Description:**
  * S1 runs 2 epochs and requires "F1 > 0". S4 runs 1 epoch and requires an `edge_scores.parquet`. With evaluation every 4 epochs, neither run evaluates, so neither check can pass. Evaluation time is never measured, so `max_epoch` will be set too high.
  * Patch ownership is split between S1 ("builder for the patches") and S4.
  * L78 implies upstream has wandb on by default. Expectation: unpatched code in S1 will prompt for a wandb login or fail.
  * No step vendors the repo at commit 770a891 or uploads the code dataset before S1.
  * S6's check uses "calibration outputs", which will hold no `edge_scores`.
* **Rationale & Recommendation:**
  * S1a: vendor at 770a891, set `WANDB_MODE=disabled`, and push the code dataset.
  * Write the export, deadline and resume patches during S1 and test them on S1's 1% smoke run. The 1% sample is random rows, seed 0, all days kept.
  * Override `eval_every=1` in S1 and S4. Record `train_s_per_epoch` (one process and two concurrent processes), `eval_s` and peak RSS in `docs/calibration.md`.
  * Size runs with `max_epoch = floor((10.5 h - bootstrap - prep - 15 min) / (epoch_s_concurrent + eval_s/eval_every))`.
  * Always keep the best-validation checkpoint, so upstream `inference.py` can regenerate scores if the export patch fails.
  * S6 uses S4's outputs.

### B7. No go/no-go gates after calibration, and the scope rests on an unmeasured epoch time - Severity: Blocker
* **Reviewer Lens:** `egm-zoom-out`, `egm-implementation-readiness`
* **Risk:** (2) failed wave. Wave 1 would launch at 03:00 on assumptions and could return under-trained or unequal runs.
* **Affected Scope:** Title (L1), §1 (L10), Constraints (L25), D1 (L31-39), D2 (L49), Attack 1-2 (L147-148), S1 (L158)
* **Discrepancy Description:**
  * The research rated Multi-PNA+EU "not planned" and MEGA-PNA "outside the day" (research L70, L88). It put Multi-GIN at 7-11 h on a T4 for 100 epochs (research L21).
  * The design takes both models on. The MEGA repo justifies that on code, but adds nothing on compute: L25 says "time per epoch on a T4 unknown".
  * Zoom-out estimate (expectation): 400 × 256 × 8192 ≈ 839M seed edges, about 2.6× Multi-GIN's budget. Scaled from the research's 7-11 h, that is roughly 18-29 h per MEGA-PNA seed.
  * Attack 2 only promises to report the deviation; it sets no threshold that changes the plan.
  * The D2 fallback has no time limit, and nothing says what the one-vs-two-process measurement decides.
* **Rationale & Recommendation:** Write these gates into §4 now, to be applied at about 02:00-02:30 and recorded in `docs/calibration.md`:
  * **G1, environment.** If the D2(b) bootstrap is not working by 00:45, switch to D2(a). Start a builder on the pandas formatter at 00:00 as insurance. If neither path gives F1 > 0 on the smoke run by 02:30, fall back to the floor in M11.
  * **G2, budget.** E is the number of epochs that fit in 10.5 h, counting evaluation time.
    * If E is at least 50% of the configured epochs, keep the config.
    * If E is 15-50%, keep the config and label the result "truncated".
    * If E is below 15%, either use neighbours [50, 50] (a disclosed deviation) or give MEGA-PNA 1 seed and the freed GPUs to Multi-PNA+EU.
    * Fix one `target_epochs` per model in `runs.yaml`.
  * **G3, two processes.** Run two per kernel only if combined throughput is at least 1.3× one process and peak RAM is at most 24 GB. Otherwise run one per kernel and halve the seed plan. Set `num_workers` explicitly.
  * **G4, at 14:30.** If any model's `target_epochs` did not fit in wave 1, wave 2 resumes those seeds and starts no new seeds for that model.

### M1. Wave 2 ends about 30 minutes before S9 must be finished - Severity: Major
* **Reviewer Lens:** all four
* **Risk:** (3) broken demo or (1) missing numbers at the deadline
* **Affected Scope:** S7 (L164), S9 (L166), buffer (L168), D3 return path (L58)
* **Discrepancy Description:**
  * Wave 2 starts at about 14:30. Adding about 11 h, plus the bootstrap and teammates launching by hand, puts its end at about 01:30-01:45 on 9 December.
  * S9 must finish by 02:00: collect zips from up to four accounts, run `ml/post`, rebuild, `/ship-check`, reviewer, push.
* **Rationale & Recommendation:**
  * Lock the deliverable on wave 1: run `ml/post` and put real artifacts in the app by about 16:00. That build ships if wave 2 fails.
  * Give wave 2 an absolute guard deadline of 00:15 IST on 9 December, whatever its start time.
  * Merge whatever arrives by about 00:45 with a single `ml/post` command. Anything later is reported as "in progress".

### M2. The seed arithmetic contradicts §1 and §6, and seeds may be trained to different budgets - Severity: Major
* **Reviewer Lens:** `egm-zoom-out`, `egm-codebase-details`, `egm-implementation-readiness`
* **Risk:** (1) wrong number
* **Affected Scope:** §1 (L10), Attack 2-3 (L148-149), S5/S7 (L162, L164), §6 (L172-174)
* **Discrepancy Description:**
  * "2 GPUs x 2 waves = 4 runs, enough for 2 seeds per model" (L149) needs both G3 to pass and wave 2 to be used for new seeds. L148 instead plans to spend wave 2 on resumes, so the user's account alone gives 1 seed per model.
  * §1 and §6 require at least 3 seeds.
  * Nothing defines "under-trained", or stops mean ± std from mixing seeds trained to different epoch counts.
  * Multi-PNA+EU is probably faster per epoch. Under a wall-clock cap it would get a larger share of its schedule than MEGA-PNA, so the "beats by more than the larger std" test would measure budget, not method.
* **Rationale & Recommendation:**
  * State the floor in §4.3: user's account only, 1 seed per model, labelled preliminary.
  * Make §6 conditional: with fewer than 3 complete seeds, criteria 1-3 are "not evaluable", with n reported.
  * Report only seeds with `epochs_run == target_epochs` in the headline; list the rest as partial.
  * Add `epochs_run / configured epochs` to every row.
  * Compare the two models at the same epoch fraction.

### M3. GPU quota is not budgeted, and no weekly reset falls before the deadline - Severity: Major
* **Reviewer Lens:** `egm-codebase-details`, `egm-implementation-readiness`, `egm-zoom-out`, `egm-design`
* **Risk:** (2) failed wave 2
* **Affected Scope:** Constraints (L19), §4 Attack 3 (L149), S0-S7 (L157-164)
* **Discrepancy Description:**
  * The user's account spends about 2 h (S1) + 1 h (S4) + 11 h (wave 1) + 11 h (wave 2) ≈ 25 h of about 30 h.
  * That T4 x2 counts one quota hour per wall-clock hour comes only from a secondary source (research L21). If it counts double, each account fits one wave, not two.
  * 2026-12-07 is a Monday. The only cited reset time, Saturday 00:00 UTC (secondary source), falls after the deadline, so hours already used this week are gone.
  * L19 says the quota is both "verified" and "unverified".
* **Rationale & Recommendation:**
  * S0: every account owner reads their remaining GPU hours from the quota page and records them in `runs.yaml`.
  * After S1, read the quota page again to measure the real T4 x2 rate.
  * Run the bootstrap and smoke test in a CPU session.
  * Size each wave to at most the remaining hours minus 1 h.
  * Put seed 0 of both models on the user's account; teammates' seeds are additions.

### M4. The resume path is unspecified and untested before wave 2 depends on it - Severity: Major
* **Reviewer Lens:** `egm-implementation-readiness`, `egm-design`, `egm-codebase-details`
* **Risk:** (2) failed wave 2. A resume could silently restart from scratch, or overwrite the best-validation export.
* **Affected Scope:** §3.1 (L78), §3.3 (L125), S4 (L161), S7 (L164)
* **Discrepancy Description:**
  * The design does not specify:
    * the `auto_resume` key syntax (unverified);
    * that checkpoints must be copied from read-only `/kaggle/input` into `/kaggle/working` (expectation);
    * what the checkpoint holds;
    * whether `best_val_f1` is restored;
    * how two output sets for one `<model>_<seed>` merge.
  * No step tests resume.
* **Rationale & Recommendation:**
  * The checkpoint holds model, optimiser, scheduler, epoch, `best_val_f1`, `best_epoch` and the RNG states.
  * On resume, copy the checkpoint and the existing `edge_scores.parquet` and `metrics.json` into the working folder, and restore `best_val_f1` before any comparison.
  * A resume runs on the same owner's account, with `runs.yaml` `resume_from: <owner>/<kernel-slug>`.
  * `ml/post` keeps the later best-validation result.
  * S4 adds a test: run 2 epochs, stop, resume, then check that epoch 3 runs and `best_epoch` is kept.

### M5. Ring recall A and B, account labels and the ring rule are undefined, and §1 promises a denominator of 370 - Severity: Major
* **Reviewer Lens:** `egm-design`, `egm-implementation-readiness`, `egm-codebase-details`, `egm-zoom-out`
* **Risk:** (1) wrong number for deliverable 3
* **Affected Scope:** §1 item 3 (L12), §3.2 (L97-102), §3.4 invariant 7 (L138), §6 (L175)
* **Discrepancy Description:**
  * None of the research's definitions (research L35-37) are carried into the design:
    * Recipe A alerts the top 1% of accounts and counts a ring if at least 50% of its accounts are alerted.
    * Recipe B flags the top 0.1% of test-window transactions and counts a ring if at least one of them is flagged. It excludes rings with no test-window transaction: 152 of 370 were evaluable in that source's split.
    * Account score is the maximum incident edge probability.
    * Rings are weakly connected components of at least 3 alerted accounts.
    * Account labels are computed per test window, because an all-time label leaks the future.
  * `scores.flagged` is the F1-threshold flag, not a 0.1% budget flag.
  * Recipe A was published on a random account split. Invariant 7 makes it a temporal adaptation, so the 82% figure is not comparable.
  * Account precision at the alert budget, which the research requires (L37), is missing.
* **Rationale & Recommendation:**
  * Add a "Ring and account metrics" block to §3.2 that writes out all the rules above, including the Patterns parser and join keys, and asserts that each pattern row matches exactly one edge.
  * Add `flagged_b01` to `scores` and `alerted_1pct` to `accounts`.
  * `metrics.json`: `ring_recall_{A,B}: {value, n_caught, n_evaluable, budget, criterion, tail_included, ci95}` and `account_precision_at_1pct`.
  * Count the 370 from the Patterns file.
  * Label A "adapted to the temporal test window".
  * Make §1 match §6.

### M6. The artifact contract cannot hold per-seed or per-model results, the ensemble rule or the deviations - Severity: Major
* **Reviewer Lens:** `egm-design`, `egm-implementation-readiness`, `egm-codebase-details`
* **Risk:** (1) wrong number and (3) broken demo. D5 says the contract is expensive to change, and S2 builds fixtures against it from 00:00.
* **Affected Scope:** §3.1 `ml/post` (L82), §3.2 (L97-102), API (L109-112), §3.4 invariant 4
* **Discrepancy Description:**
  * `scores` has "one row per test edge per model" but no seed, so it does not say which seed's probability is stored.
  * `accounts`, `rings` and `ring_edges` have no `model` column.
  * "Builds the seed ensemble" has no method.
  * The merged `metrics.json` has no per-seed values, no `epochs_run`, no status and no `preliminary` flag, though §4 promises to report deviations and label preliminary results.
  * The two files named `metrics.json` have different schemas.
* **Rationale & Recommendation:** Decide these before S2:
  * `mega_pna_ens.prob` is the mean over valid seeds, reported as a separate row with no std, and kept only if at least 2 seeds arrive.
  * The single-model rows in `scores` use the median-validation-F1 seed.
  * `flagged` is the per-model threshold tuned on validation.
  * Accounts and rings come from one named default model (or add a `model` column and `?model=`).
  * Per model: `runs: [{seed, epochs_run, max_epoch_config, status, code_version, f1_argmax, f1_tuned}]` and `preliminary: n_seeds < 3`.
  * Rename the per-run file `run_metrics.json`.
  * `ml/post` validates against the same schema module the backend uses, so a mismatch cannot first appear at 02:00.

### M7. The tail cutoff and split membership have no source - Severity: Major
* **Reviewer Lens:** `egm-codebase-details`, `egm-design`
* **Risk:** (1) wrong number
* **Affected Scope:** §3.2 (L96 `split`, `in_tail`, `ts`; L102 `f1_no_tail`), §3.4 invariants 1, 5 and 7
* **Discrepancy Description:**
  * `in_tail` has no cutoff. The research flags conflicting tail counts (1,108 rows, 655 laundering, versus "all laundering").
  * `f1_no_tail` is a single number with no std, which breaks invariant 3.
  * The per-run output exports only val and test IDs, so `ml/post` would have to re-implement the day-boundary split.
  * Expectation: the formatted timestamps are not unix seconds.
* **Rationale & Recommendation:**
  * Define `in_tail = raw Timestamp >= 2022-09-11 00:00` (naive dataset clock). Take `ts` from the raw CSV.
  * Report `f1_no_tail_{argmax,tuned}_{mean,std}` per model, and ring recall B with and without the tail.
  * The trainer writes `split_ids.parquet` (`edge_id`, `split`) for each run.
  * New invariant: that file is identical across runs and matches `transactions.split`.
  * Log the counts of tail rows and positives.

### M8. Getting code and data into teammate kernels, and their outputs back, is undefined - Severity: Major
* **Reviewer Lens:** `egm-implementation-readiness`, `egm-zoom-out`, `egm-design`, `egm-codebase-details`
* **Risk:** (2) failed wave. A teammate could run stale code, have no internet or the wrong accelerator, or fail unseen. Outputs could be lost.
* **Affected Scope:** D3 (L55-58), §3.1 (L79), §3.3 bootstrap failure path (L124), S0 (L157), S5 (L162)
* **Discrepancy Description:**
  * Teammates launch "by hand". The `monitor` sees only the user's account, so the 15-minute bootstrap check does not cover teammates.
  * Retrieving a shared private kernel's output is unverified (L58).
  * Each teammate must be phone-verified (needed for internet and uv), have quota left, and be awake at 03:00, 14:30 and about 00:30.
  * Nothing pins the code version, and the mount path is unverified.
* **Rationale & Recommendation:**
  * `make_kernels.py` writes one notebook per (teammate, wave) with the owner, seeds and expected git sha built in.
  * Cell 1:
    * locates inputs with a glob over `/kaggle/input`;
    * asserts that the code dataset's `VERSION` file equals that sha;
    * asserts `torch.cuda.device_count() == 2`;
    * asserts internet access.
  * Give each teammate a 5-line checklist, and have them dry-run it on CPU during S1.
  * Return path: output zips named `<owner>_<wave>.zip` go to one shared location chosen before 03:00.
  * The S5 check becomes: at T+45 min, each owner pastes the log tail. `ml/post` writes `runs_manifest.json` listing missing runs.
  * S0 confirms phone verification, quota and availability for every teammate in writing by 02:00.

### M9. Published numbers and upstream-repo facts are marked verified but are not in the supplied material - Severity: Major
* **Reviewer Lens:** `egm-codebase-details`, `egm-design`
* **Risk:** (1) wrong number in the `published` block and the results table
* **Affected Scope:** Title and §1 (L1, L10), Constraints (L23-25), D1 (L36), §3.2 `published` (L102), §6 (L172-173)
* **Discrepancy Description:**
  * "74.01 ± 1.55" for MEGA-PNA and "67.35 ± 2.89" for the MEGA authors' re-run do not appear in the research report. It gives only "MEGA-PNA (74.0)" and "re-runs 67-68" (research L70, L88).
  * "State of the art" conflicts with FraudGT at 76.1 in the research (L88).
  * The repo facts (commit 770a891, the configs, `auto_resume`, `inference.py`, the split, the metric, "400 epochs x 256 iterations", "eval every 4 epochs") are marked verified. No copy of the code exists, so the reviewers could not confirm them.
  * Only 68.16 ± 2.65 matches the research.
* **Rationale & Recommendation:**
  * When vendoring at 770a891 in S1a, quote the config lines and file paths for each claim in a short appendix.
  * Check 74.01 ± 1.55 and 67.35 ± 2.89 against the MEGA TMLR paper (arXiv 2412.00241) and record the table number in `published`; until then mark them unverified.
  * Replace "state of the art" with "best GNN in the MEGA paper", or cite FraudGT 76.1.

### M10. Dashboard scope and the agent-duo run compete with the GPU critical path - Severity: Major
* **Reviewer Lens:** `egm-zoom-out`
* **Risk:** (3) broken demo, and a possible delay to the wave 1 launch
* **Affected Scope:** §1 item 2 (L11), §3.1 frontend (L84), §3.2 HTTP API (L104-114), S3 (L160)
* **Discrepancy Description:**
  * S3 is a 13-hour Claude + Codex duo that starts at 01:00, while S1-S4 need the orchestrator's attention, on a laptop with 4.2 GB free.
  * The scope is five pages, eight endpoints, cursor pagination and six filters. §1 needs three views.
  * "Started with one command" does not name the command.
* **Rationale & Recommendation:**
  * Start the dashboard after the 03:00 launch, with one builder.
  * Build three pages (Alerts with the metrics table, Accounts, Rings) and use limit/offset with a 500 cap.
  * Keep the `min_prob` and `label` filters and drop `/api/transactions/{edge_id}`.
  * Name the start script that runs the API and `next start`.
  * The model card moves to the README (low priority).
  * Cap the nodes per ring in `/api/rings/{id}`, in case the alerted accounts form one large component (expectation).

### M11. No fallback that works without the Kaggle GNN stack - Severity: Major
* **Reviewer Lens:** `egm-zoom-out`
* **Risk:** (3) broken demo and (1) no numbers at all if S1 fails. It becomes a Blocker if G1 fails.
* **Affected Scope:** D2 (L41-49), Attack 1 (L147), §1 item 2 (L11)
* **Discrepancy Description:** D2(b) and D2(a) are both unverified. The research's laptop GBT stages, which also checked the split and labels at about 20 F1, were dropped without discussion.
* **Rationale & Recommendation:**
  * Add `gbt_baseline` to the `model` enum now; it is cheap while the contract is still open.
  * If G1 fails, a builder trains LightGBM on degree and fan-in/fan-out features (laptop or Kaggle CPU) and writes `scores.parquet` under the same contract. The dashboard and ring layer then run unchanged.
  * Optionally run the raw-feature Stage 0 during S6 to check labels and split.

### M12. Fixture-only invariant tests cannot fail - Severity: Major
* **Reviewer Lens:** `egm-implementation-readiness`
* **Risk:** (1) wrong number. The tests would give false assurance before real numbers are built.
* **Affected Scope:** §3.1 fixtures (L85), S2 (L159), S6 (L163)
* **Discrepancy Description:** The fixtures are generated to satisfy §3.2, so tests run only on them pass by construction.
* **Rationale & Recommendation:** Add one deliberately broken fixture per invariant, and assert that each test fails on its broken fixture. Broken fixtures to cover:
  * overlapping splits;
  * a threshold chosen on test;
  * a shuffled `edge_id`;
  * an orphan `ring_edges` ID.

  Run the invariants on S4's real output as well.

### M13. `transactions.parquet` may be too large to push, so a fresh clone cannot run the demo - Severity: Major
* **Reviewer Lens:** `egm-design`
* **Risk:** (3) broken demo from the pushed repo
* **Affected Scope:** §3.2 (L96), S9 (L166)
* **Discrepancy Description:** Expectation: about 5M rows × 14 columns is likely to exceed GitHub's 100 MB per-file limit. The data is CDLA-Sharing-1.0 (research L84), which attaches share-alike terms if redistributed.
* **Rationale & Recommendation:**
  * Limit the shipped file to test-window edges plus edges referenced by `patterns` or `ring_edges`.
  * Check the size in S9, or ship artifacts as a release asset with a fetch script.
  * Keep the licence notice.

### N1. The D1 switch rule cannot fire in time - Severity: Nit
* **Reviewer Lens:** all four
* **Affected Scope:** D1 (L39)
* **Description and recommendation:** "Far below 64 on validation" cannot be judged after 2 calibration epochs, and switching codebases after 03:00 is not possible. Replace it with: "If Multi-PNA+EU ends below 64, report it as a replication gap with the 67.35 re-run as context."

### N2. Environment pins - Severity: Nit (decide during S1)
* **Reviewer Lens:** `egm-codebase-details`, `egm-implementation-readiness`
* **Affected Scope:** Constraints (L24), D2 (L45-47)
* **Description and recommendation:**
  * D2(b) picks Python 3.10 and calls it "the authors' own pins", but upstream is 3.9. Pin 3.9, or state why 3.10.
  * Write the exact commands, including the PyTorch cu118 index URL.
  * The fallback D2(a) should use "image torch as printed by S1", because the image may move from 2.11 to 2.14 mid-week (research L9).

### N3. Kaggle setup details - Severity: Nit (can stop a teammate kernel)
* **Reviewer Lens:** `egm-codebase-details`, `egm-implementation-readiness`
* **Affected Scope:** §3.1 (L79), Constraints (L19, L26), S0 (L157)
* **Description and recommendation:**
  * List the `kernel-metadata.json` fields: `enable_gpu`, `enable_internet`, `dataset_sources`. Whether the CLI can select T4 x2 is unverified.
  * Add `pip install kaggle` to S0.
  * The 15 GB VRAM figure is not in the research; print `torch.cuda.get_device_properties` in S1.

### N4. Research controls dropped without saying so - Severity: Nit (disclosure)
* **Reviewer Lens:** all four
* **Affected Scope:** §3.4 (L130-139), §3.5 (L143)
* **Description and recommendation:**
  * List the payment-format ablation in §3.5 as out of scope because of GPU cost. The research says "always run" it (L29), and ACH carries 86.6% of laundering. Add a caveat on the model card.
  * Log the positive count (expected 5,177, not 3.6K) and the tail counts in `metrics.json`.
  * State the scope reversal from the research plan explicitly.

### N5. Small schema and statistics details - Severity: Nit
* **Reviewer Lens:** `egm-design`, `egm-implementation-readiness`, `egm-codebase-details`
* **Affected Scope:** §3.2 (L90, L99), §6 (L174-175)
* **Description and recommendation:**
  * Name which file `config_sha256` hashes, and take `code_version` from the git sha in `VERSION`.
  * Define `overlap` (account Jaccard, best match), and make `total_amount_usd` null unless all of the ring's edges are in USD.
  * Choose the "best model" for ring recall by validation F1.
  * Print each seed's value beside mean ± std.
  * The fourth trainer patch (`test_pr_auc`, `test_precision`) is simpler as an `ml/post` computation.
  * State account labels as computed over the test window.

### N6. Low priority: matters only for a longer-lived project
* **Reviewer Lens:** `egm-zoom-out`, `egm-design`, `egm-implementation-readiness`, `egm-codebase-details`
* **Affected Scope:** Header (L3 vs L18), D4/S8 (L68, L165), S2 (L159), §3.1, §4
* **Description and recommendation:**
  * Use one "now" timestamp: the design has both 23:45 and 23:10.
  * Drop S8 (live CPU scoring endpoint) for this deadline.
  * Use one schema mechanism (pyarrow) rather than pydantic and pyarrow.
  * Two gaps against the review standards: §3.1 lists directories rather than exact files, and D5 has no alternatives. §4 lists no data-licence risk.

---

## Traceability

| Consolidated | Raw findings merged |
| --- | --- |
| B1 | zoom-out 1; impl B3; design B2; codebase M1 |
| B2 | impl B2; design B1 |
| B3 | codebase B1; impl B5; design B3 |
| B4 | zoom-out 5; codebase M3; impl B6; design B4 |
| B5 | impl B1; zoom-out 7; codebase M2 (part), M10; design M7 (part), N9; impl N4 |
| B6 | codebase B2; impl B4, N3; zoom-out 8; impl M10 (part) |
| B7 | zoom-out 3; impl M9, M11 |
| M1 | zoom-out 2; codebase M11; impl M1; design M10 |
| M2 | zoom-out 4, 6; codebase M4; impl M3 |
| M3 | codebase M5; impl M2; zoom-out 12 (part); design N7 |
| M4 | impl M4; design M6 |
| M5 | design M1, M3, N4; impl M8; codebase M9 (part), N8; zoom-out 9 |
| M6 | design M2, M5, N12; impl M7; codebase N9; zoom-out 15 |
| M7 | codebase M8, M9 (part); design M4, M7 (part) |
| M8 | impl M5, M6; zoom-out 12; design N6; codebase N5 |
| M9 | codebase M6, M7; design N10 |
| M10 | zoom-out 11; design N5 |
| M11 | zoom-out 10 |
| M12 | impl M10 |
| M13 | design M9 |
| N1 | zoom-out 13; codebase N7; impl N1; design M8 (part) |
| N2 | codebase M2 (part), N4; impl N2 |
| N3 | codebase N2, N3, N5; impl N8 |
| N4 | zoom-out 16; codebase N6; design M8 (part) |
| N5 | impl N5; design N1, N2, N3, N8; codebase N8 |
| N6 | zoom-out 14, 17; codebase N1, N10; impl N6, N7, N9; design N11 |

Severity disagreements resolved here:

* B4 was rated Major by zoom-out and codebase-details, and Blocker by implementation-readiness and design. It is a Blocker because S2 fixes the contract at 00:00.
* B5 was spread across Major findings by three reviewers and was a Blocker for implementation-readiness. It is a Blocker because wave 1 has no input path without it.
* Codebase-details rated the Python pin Major; it is N2 here because the D2 fallback covers it.
