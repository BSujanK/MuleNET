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
- `MegaGNN/utils.py` copies the source run into the destination before the custom trainer loads it.
- `configs/mulenet/AML-Small-HI-MEGA-PNA.yaml` and `configs/mulenet/AML-Small-HI-Multi-PNA-EU.yaml` add Kaggle runtime overrides to the upstream configs.
- `requirements.txt` pins a PyArrow release compatible with the trainer's NumPy 1.x environment.
- `tests/test_export.py` verifies the artifact contract and resume, cache and CSV helpers on CPU.
