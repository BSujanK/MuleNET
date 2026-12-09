# MuleNet patches to MEGA-GNN-TMLR

Base: upstream `770a891`, vendored as `fa30f63`.

- `MegaGNN/config/misc_config.py` adds the wall-clock budget and the source run directory for continuation.
- `MegaGNN/datasets/aml_dataset.py` carries the formatted `EdgeID` through the split graphs as a sampled edge attribute.
- `MegaGNN/datasets/aml_dataset.py` exports the loader's split masks and raw row mapping, including backfills from existing cached graphs.
- `MegaGNN/datasets/aml_dataset.py` locks cache builds and atomically publishes cache files so concurrent trainers can share the result.
- `MegaGNN/datasets/aml_dataset.py` selects the pandas CSV reader when `datatable` is unavailable.
- `MegaGNN/datasets/jodie_dataset.py` drops unused `datatable` imports so importing the trainer works without the package.
- `MegaGNN/graphgym/checkpoint.py` atomically saves training state and restores Python, NumPy, Torch CPU and training-device CUDA RNG state.
- `MegaGNN/graphgym/checkpoint.py` can retain the best checkpoint alongside the latest continuation checkpoint.
- `MegaGNN/main.py` starts the custom trainer's wall-clock budget before configuration and dataset setup.
- `MegaGNN/mulenet.py` adds CPU-only helpers for CSV formatting, dataset sidecars, cache locking, best-epoch exports, the F1 check and continuation.
- `MegaGNN/train/custom_train.py` exports every new validation F1 best and runs export-only inference for target edges omitted by the sampler.
- `MegaGNN/train/custom_train.py` saves resumable checkpoints, restores the best export and ends the session cleanly at the wall-clock limit or target epoch.
- `MegaGNN/utils.py` turns on `train.auto_resume` when `train.resume_from` is set, and copies the source run into the destination only when the destination has no checkpoint yet, so a restarted session keeps its own newer checkpoints. The trainer raises `FileNotFoundError` if the source holds no checkpoint.
- `MegaGNN/train/custom_train.py` exports scores only for AML Small-HI runs, and applies continuation to those runs and to any run with a wall-clock budget or a source run. There, `max_epoch` is the total epoch target rather than a count added to the start epoch, and the zero-shot evaluation is skipped. Other datasets keep upstream `auto_resume`. The export requires `metric_best: f1`, `metric_agg: argmax` and the `hetero_edge` head, and fails before training otherwise.
- `MegaGNN/mulenet.py` writes `run_metrics.json` with `target_epochs` and `stopped_reason` (`in_progress`, `max_epoch` or `wall_clock`), and logs `EXPORT_MISMATCH` lines, which the Kaggle scripts collect, and `EXPORT_COVERAGE` lines; an export that misses target edges raises `ValueError`.
- `MegaGNN/graphgym/checkpoint.py` loads checkpoints on the CPU with `weights_only=False`, so a checkpoint saved on GPU with its training state loads anywhere.
- `MegaGNN/train/custom_train.py` logs the best epoch as its epoch number, counting epochs kept from an earlier session, instead of an index into the current session.
- `configs/mulenet/AML-Small-HI-MEGA-PNA.yaml` copies `configs/PNA/AML-Small-HI-MEGA-PNA.yaml`, and `configs/mulenet/AML-Small-HI-Multi-PNA-EU.yaml` copies `configs/PNA/AML-Small-HI-Multi-PNA.yaml` under a new name. Both change only `out_dir` and `dataset.dir` to Kaggle paths, `wandb.use` to `False`, `ckpt_period` to 4 (equal to `eval_period`), and add `max_wall_hours: 10.5`.
- `requirements.txt` pins a PyArrow release compatible with the trainer's NumPy 1.x environment.
- `tests/test_export.py` verifies the artifact contract and resume, cache and CSV helpers on CPU.
