# MuleNet

Graph neural networks that flag money-laundering transfers and mule rings in IBM's synthetic AMLworld bank data, with
a dashboard for looking through the alerts.

![Licence](https://img.shields.io/github/license/BSujanK/MuleNET)
![Last commit](https://img.shields.io/github/last-commit/BSujanK/MuleNET)

MuleNet re-trains two published models on the AMLworld HI-Small dataset, checks their scores against the papers, and
loads their predictions into a FastAPI and Next.js dashboard.

- **A replica of IBM's Multi-PNA+EU** (Multi-GNN, AAAI 2024) scores 68.40 ± 1.54 test F1 against the published 68.16 ± 2.65.
- **MEGA-PNA** (MEGA-GNN, TMLR) scores 75.98 ± 1.33 against the published 74.01 ± 1.55. Averaging four seeds gives 77.59.
- **Mule rings.** Flagged accounts are grouped into 180 rings. For 175 of the 183 laundering patterns active in the
  test days, at least half the pattern's accounts are alerted. Under the stricter test, at least one of the pattern's
  transfers among the top 0.1% of scores, 123 of 183 are caught.
- **Free GPUs only.** Every model was trained on Kaggle T4s, with checkpoints that let a run continue in a new session.

## Results

Test days 9 to 18 Sep 2022: 863,900 transfers, 1,611 of them laundering. Training uses 1 to 6 Sep and validation 7 to 8
Sep. The score is F1 on the laundering class at a 0.5 cut-off, mean ± standard deviation over seeds.

| Model | Seeds | Test F1 | Published |
|---|---|---|---|
| Multi-PNA+EU (IBM replica) | 2, all 250 epochs | 68.40 ± 1.54 | 68.16 ± 2.65 |
| MEGA-PNA | 4, stopped by the time limit | 75.98 ± 1.33 | 74.01 ± 1.55 |
| MEGA-PNA, 4-seed average | one combined model | 77.59 | not published |

Per-seed scores, thresholds tuned on validation and ring recall are in [docs/results.md](docs/results.md).

![MuleNet Overview: flagged volume, ring recall, alerted accounts, detected rings and the live alert list](docs/img/overview.png)

## Quick start

Needs Python 3.13 and Node.js 24. A fresh clone runs the dashboard on small synthetic fixtures in `artifacts/fixtures`.

```sh
git clone https://github.com/BSujanK/MuleNET.git
cd MuleNET
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements-dev.txt
npm ci --prefix app/frontend
node scripts/dev.mjs
```

Open http://localhost:3000. The API listens on port 8000. Run `python -m pytest ml/post app/backend` to check the
artifact contract and the API.

## Usage

### Train on Kaggle

`ml/kaggle/train.py` is a Kaggle script that clones this repo at a fixed commit, builds the environment, and trains one
job on each of the two T4 GPUs. Copy it, replace `__COMMIT__` and `__WALL_HOURS__`, and set `OWNER` and `JOBS`
(model, seed, GPU, epochs). A job listed in `RESUME` continues from the checkpoints of an earlier run. Push it with
the Kaggle CLI and a `kernel-metadata.json` whose only data source is the public dataset
`ealtman2019/ibm-transactions-for-anti-money-laundering-aml`:

```sh
kaggle kernels push -p <kernel folder> --accelerator NvidiaTeslaT4 -t 43200
```

Attach only public inputs. A notebook with a private dataset or another notebook as input sat in the GPU queue for
15 minutes or more, while one with only the public dataset started within a minute. This needs a Kaggle account and was
run from Kaggle, not from this README.

### Build the dashboard data

`ml/post/build.py` merges the runs, tunes each model's threshold on the validation days, averages the MEGA-PNA seeds,
scores accounts, extracts rings and writes the Parquet files the dashboard reads:

```sh
python -m ml.post.build --runs <runs dir> --raw HI-Small_Trans.csv --patterns HI-Small_Patterns.txt \
  --cache <processed_cache> --out <artifacts dir>
```

`processed_cache` is the trainer's preprocessed graph, saved by `ml/kaggle/calibrate.py`. Point the dashboard at the
result with `MULENET_ARTIFACTS=<artifacts dir> node scripts/dev.mjs`. The CSV and pattern files come from the Kaggle
dataset above.

### Check everything

`node scripts/verify.mjs` runs the Python tests, then the frontend's lint, typecheck, tests and production build.

## How it works

```mermaid
flowchart LR
  A[AMLworld HI-Small CSV] --> B[Kaggle T4 runs<br/>ml/kaggle/train.py]
  B --> C[Per-edge val/test scores<br/>plus checkpoints]
  C --> D[ml/post/build.py<br/>thresholds, ensemble, rings]
  P[Laundering patterns file] --> D
  D --> E[Parquet + metrics.json]
  E --> F[FastAPI + DuckDB<br/>app/backend]
  F --> G[Next.js dashboard<br/>app/frontend]
```

- `ml/megagnn` is MEGA-GNN-TMLR, vendored with patches that export every edge's validation and test score and save a
  checkpoint at every evaluation ([PATCHES.md](ml/megagnn/PATCHES.md)).
- The split is by time, as in the papers, so the model is always scored on days it never trained on.
- Rings are connected groups of alerted accounts, matched against the dataset's 370 known laundering patterns.
- The dashboard is read-only: every number on it comes from the saved predictions.

## Documentation

- [docs/design.md](docs/design.md): design, decisions and success criteria
- [docs/design-review.md](docs/design-review.md): the review of that design and how each point was resolved
- [docs/research-report.md](docs/research-report.md): the research on IBM's papers, the dataset and free GPU limits
- [docs/results.md](docs/results.md): full results
- [app/README.md](app/README.md): running the dashboard and its settings

## Limitations

- AMLworld is synthetic. Nothing here has been tested on real bank data, and it is not fit for real AML decisions.
- Only HI-Small was run. Multi-PNA+EU has 2 seeds where the design asked for 3, so the dashboard marks it preliminary.
- The MEGA-PNA runs stopped at the time budget each session was given (10.5 or 11.25 hours, inside Kaggle's 12-hour
  limit) after 92 to 99 of 210 epochs. Their best validation epochs were 27 to 43, well before the stop.
- The test days end with a dense run of laundering from 11 Sep (1,108 transfers, 655 laundering). Without it the
  4-seed average scores 65.95 F1. [docs/results.md](docs/results.md) gives both figures.
- The models use the payment format as an input, as the papers do. In HI-Small, 4,483 of the 5,177 laundering transfers (87%) are
  paid by ACH, so that field carries much of the signal. The ablation without it was not run.
- The dataset's licence is set on its Kaggle page and is separate from this repo's.

## Credits and licence

Built by B Sujan Kumar and Apeksha Sanjay Hudali, who ran the second Kaggle account's training.

The models come from IBM Research's Multi-GNN (arXiv 2306.11586) and MEGA-GNN (arXiv 2412.00241). The data is IBM's
AMLworld, from "Realistic Synthetic Financial Transactions for Anti-Money Laundering Models" (NeurIPS 2023).
`ml/megagnn` keeps its own MIT licence and notice.

MuleNet is released under the [MIT licence](LICENSE).
