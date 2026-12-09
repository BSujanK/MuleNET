# Calibration and gates

The design (§7, B7) sets four gates for the Kaggle runs. This page records what was measured and which branch each
gate took. Source: the calibration kernel's `summary.json` (third and final calibration run, commit `d2839ff`) and
the training runs' `run_metrics.json`.

## Environment (gate G1)

The first two calibration runs failed at the final import check. In the third, every setup step returned 0 on a
Kaggle T4 x2 host (4 CPUs, 31 GB RAM): clone, uv, the Python environment, PyTorch 2.2.2 with CUDA 11.8, PyTorch
Geometric, the other dependencies, GenAgg, the `ports_cpp` extension and the import check. **G1 passed**, so the patched upstream trainer ran in its own uv environment and no fallback model was
needed. `gbt_baseline` was never built.

## Patch smoke test (B6)

| Step | Seconds | Result |
|---|---|---|
| MEGA-PNA, 32 iterations, including preprocessing the CSV | 476.5 | exports, labels and F1 check passed |
| Multi-PNA+EU, 32 iterations | 419.9 | exports, labels and F1 check passed |
| Both at once, one per GPU, 32 iterations each | 435.0 | both returned 0 |
| MEGA-PNA stopped by a near-zero wall-clock budget | 175.8 | export written, `stopped_reason` set |
| The same run continued with `train.resume_from` | 349.0 | reached epoch 3 from the saved checkpoint |

The preprocessed graph is 1.4 GB. The F1 check logged two `EXPORT_MISMATCH` lines, both a 0.0001 difference between
the exported and logged F1 (0.0101 against 0.0102), from near-ties at a probability of 0.5.

## Two processes per kernel (gate G3)

Running both models side by side took 435 s, against 420 s for Multi-PNA+EU alone, so two processes nearly doubled
the work done per hour. **G3 passed** on throughput, and every wave ran two jobs per kernel. Peak RAM was not recorded,
so the 24 GB condition was not checked; no run failed for memory.

## Epoch budget (gate G2)

Measured on the training runs, as total training seconds over epochs run, evaluation included:

| Model | Seconds per epoch | Epochs in 10.5 h (E) | Configured epochs | E as a share |
|---|---|---|---|---|
| MEGA-PNA | about 403 | about 94 | 210 | about 45% |
| Multi-PNA+EU | about 300 | about 126 | 250 | about 50% |

Both fell in the 15–50% band, so **G2 kept the configured epochs and labelled the runs truncated**. Wave 1 used a
10.5-hour budget and wave 2 used 11.25 hours.

## Wave 2 (gate G4)

G4 says seeds that did not reach `target_epochs` in wave 1 are resumed, with no new seeds for that model. Multi-PNA+EU
seeds 18 and 42 were resumed from epoch 124 and finished all 250 epochs. **MEGA-PNA departed from G4:** its seeds were
not resumed, and two new seeds (0 and 1) were started. Both wave-1 MEGA-PNA seeds had peaked on validation at epoch 31
and stayed flat for the next 60 epochs, so more epochs were unlikely to help, while more seeds tightened the estimate.
The user approved this plan on 8 Dec 2026.
