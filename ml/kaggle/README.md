Kaggle scripts. Both need a T4 x2 notebook with Internet on, and attach only the public AMLworld dataset
(`ealtman2019/ibm-transactions-for-anti-money-laundering-aml`): a private input made notebooks wait in the GPU queue.

`calibrate.py` measures and checks before a training wave. It times 32-iteration runs of MEGA-PNA and Multi-PNA+EU,
alone and side by side on the two GPUs; runs a wall-clock stop followed by a resume; checks the exports, the label
column and the F1 check; and saves the trainer's preprocessed graph as `/kaggle/working/processed_cache`.
Results: [docs/calibration.md](../../docs/calibration.md).

`train.py` is the training script for one wave. Copy it, fill in `__COMMIT__` and `__WALL_HOURS__`, and set:

- `OWNER`: the Kaggle user who runs it.
- `JOBS`: `(model, seed, gpu, target epochs)` per job, one job per GPU. The script stops if there are fewer GPUs than
  distinct GPU ids, or if the repo cannot be reached.
- `RESUME`: `{(model, seed): (folder, checkpoint names)}` for jobs that continue an earlier run. The files are fetched
  from `RESUME_BASE`, raw GitHub files pinned to one commit.

It clones the repo at `COMMIT`, builds a uv environment with PyTorch Geometric and the `ports_cpp` extension, and
starts the jobs. If a `processed_cache` happens to be attached under `/kaggle/input` it is reused; otherwise the
first job preprocesses the CSV under a lock. If any job exits with an error in the first 30 minutes, all jobs are
stopped. Outputs: `/kaggle/working/runs/<config>-gpu<N>/<seed>/` per job, and `/kaggle/working/wave/` with `summary.json`
(step return codes, host, resume source, exported metrics, `EXPORT_MISMATCH` lines), `setup.log` and one log per job.
