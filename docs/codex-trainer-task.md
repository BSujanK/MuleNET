# Codex task: finish the MuleNet trainer patches in `ml/megagnn`

`ml/megagnn/` is a vendored copy of github.com/hcagri/MEGA-GNN-TMLR at commit 770a891, committed as `fa30f63`. It trains MEGA-PNA and IBM's Multi-PNA+EU on the AMLworld HI-Small anti-money-laundering dataset, on Kaggle T4 GPUs, in sessions capped at 12 h. Read `docs/design.md` §3.2 ("Per-run output") and §7 (B1–B6, M4, M7) first.

Commit `1032b1a` already adds the per-edge export at the best validation epoch, through `MegaGNN/mulenet.py` and `MegaGNN/train/custom_train.py`. A previous worker left uncommitted, possibly half-finished, edits in these files:
- `MegaGNN/config/misc_config.py`
- `MegaGNN/graphgym/checkpoint.py`
- `MegaGNN/mulenet.py`
- `MegaGNN/utils.py`

Review them with `git diff`, keep what is correct and finish the rest.

## Required behaviour

All of the following must hold when the work is finished.

1. [x] **Export at every new best validation F1.** Whenever a new best validation F1 is reached (upstream's own selection rule), write these files atomically, by writing to a temp file and then renaming:
   - `<run_dir>/export/edge_scores.parquet` with columns `edge_id int64` (the dataset's `EdgeID`), `split` ("val" or "test"), `prob float32` (softmax probability of class 1) and `label int8` (the true label as the loader sees it). Each val and test edge appears exactly once.
   - `<run_dir>/export/run_metrics.json` with keys: model, seed, config_sha256, code_version (env `MULENET_COMMIT` or "unknown"), best_epoch, epochs_run, target_epochs, val_f1, test_f1, test_precision, test_recall, test_pr_auc, train_seconds, gpu_name, torch_version and stopped_reason.
     - `model` is `mega_pna` if `gnn.multi_edge_agg` is true. Otherwise it is `multi_pna_eu`.
2. [x] **F1 self-check at export time.** Recompute test F1 from the exported probs and labels with upstream's decision rule. If it differs from upstream's logged test F1 by more than 1e-6, log a line starting `EXPORT_MISMATCH`.
3. [x] **Wall-clock stop.** Add the config key `train.max_wall_hours` (float, 0 = off). After each epoch, if elapsed time plus the mean epoch time (including eval) would exceed the limit:
   - save a checkpoint;
   - make sure the export is current;
   - set `stopped_reason: "wall_clock"`;
   - exit 0.

   On a normal finish, `stopped_reason` is `"max_epoch"`.
4. [x] **Resume.** Add the config key `train.resume_from` (string path, default ""). If it is set, copy that previous run directory (which may be read-only) into the new run dir before `auto_resume` loads the checkpoint. The checkpoint must restore model, optimizer, scheduler, epoch, best val F1, best epoch and RNG states, so the best-so-far export is not overwritten by a worse epoch after a resume.
5. [x] **Once-per-dataset-build exports.** Write these into the processed cache directory:
   - `edge_map.parquet`: `EdgeID int64` and `raw_row int64`, the 0-based row in `HI-Small_Trans.csv`.
   - `split_ids.parquet`: `edge_id int64` and `split` in train, val or test, from the loader's own split.
6. [x] **Shared processed cache.** Two training processes, one per GPU, run at once with different `out_dir` but the same `dataset.dir`. Guard the processed-cache build with a file lock (`fcntl.flock` on Linux) so the second process waits, then reuses the cache.
7. [x] **Optional `datatable`.** If `import datatable` fails, fall back to pandas with byte-identical `formatted_transactions.csv` output.
8. [x] **Run configs.** Add `configs/mulenet/AML-Small-HI-MEGA-PNA.yaml` and `configs/mulenet/AML-Small-HI-Multi-PNA-EU.yaml` as copies of `configs/PNA/AML-Small-HI-MEGA-PNA.yaml` and `configs/PNA/AML-Small-HI-Multi-PNA.yaml`. Change only:
   - `wandb.use: False`
   - `out_dir` and `dataset.dir` set to `/kaggle/working/out` and `/tmp/data`
   - `train.ckpt_period` equal to `train.eval_period`
   - `train.max_wall_hours: 10.5`

   Model hyperparameters, sampling and epochs stay exactly as upstream.
9. [x] **Patch record.** `PATCHES.md` lists every changed upstream file, with one line per change and the reason.

## Rules

- **Do not change upstream behaviour.** Training, sampling, the split, the model and the metric stay identical. Patches are minimal and match upstream style, with no reformatting.
- **Only these paths:** touch only `ml/megagnn/` and `docs/codex-trainer-task.md` (to tick items).
- **Local checks.** This Windows laptop cannot install torch 2.2 + PyG.
  - Keep the pure logic (edge-id mapping, writers, metrics builder, F1 check, wall-clock decision, resume copy) in numpy/pyarrow functions in `MegaGNN/mulenet.py`. Unit-test them in `ml/megagnn/tests/test_export.py`.
  - Run the tests with `.venv/Scripts/python -m pytest ml/megagnn/tests -q` from the repo root.
  - Also run `python -m py_compile` on every changed file.
- **Public repo:** no absolute user paths, emails or secrets.
- **Commits:** commit each finished item with a clear message. End every message with a blank line and `Co-Authored-By: Codex <noreply@openai.com>`. Run `git push origin main` at the end.

## Report

Finish with a short report covering:
- what was changed per item;
- the pytest output;
- how edge ids are mapped, citing upstream file:line;
- anything you could not verify without a GPU.
