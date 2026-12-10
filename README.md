# MuleNet

Graph neural networks and an early-warning model that flag money-laundering transfers and mule rings in IBM's
synthetic AMLworld bank data, with an analyst dashboard for alerts, rings and cases.

[![CI](https://github.com/BSujanK/MuleNET/actions/workflows/ci.yml/badge.svg)](https://github.com/BSujanK/MuleNET/actions/workflows/ci.yml)
![Licence](https://img.shields.io/github/license/BSujanK/MuleNET)
![Last commit](https://img.shields.io/github/last-commit/BSujanK/MuleNET)

MuleNet re-trains two published models on the AMLworld HI-Small dataset, checks their scores against the papers, adds
a model that only looks at the past so alerts could be raised as money moves, and serves all of it to a FastAPI and
Next.js dashboard.

- **A replica of IBM's Multi-PNA+EU** (Multi-GNN, AAAI 2024) scores 68.40 ± 1.54 test F1 against the published 68.16 ± 2.65.
- **MEGA-PNA** (MEGA-GNN, TMLR) scores 75.98 ± 1.33 against the published 74.01 ± 1.55. Averaging four seeds gives 77.59.
- **Early warning.** A gradient-boosted model that sees only transfers from earlier minutes flags 81 of the 86
  laundering patterns that start in the test days. With alerts sent hourly, the median first alert comes 0.73 hours
  after a pattern's first transfer, when 14.1% of the caught patterns' money has moved.
- **Rings and cases.** Alerted transfers are grouped into rings. Each ring opens a case with its growth over time, the
  transfer network, the features behind the alerts, a draft narrative and an append-only case log.
- **Free GPUs only.** Every GNN was trained on Kaggle T4s, with checkpoints that let a run continue in a new session.

## Results

Test days 9 to 18 Sep 2022: 863,900 transfers, 1,611 of them laundering. Training uses 1 to 6 Sep and validation 7 to 8
Sep. The score is F1 on the laundering class, mean ± standard deviation over seeds; thresholds come from validation.

| Model | Seeds | Test F1 | Published |
|---|---|---|---|
| Multi-PNA+EU (IBM replica) | 2, all 250 epochs | 68.40 ± 1.54 | 68.16 ± 2.65 |
| MEGA-PNA | 4, stopped by the time limit | 75.98 ± 1.33 | 74.01 ± 1.55 |
| MEGA-PNA, 4-seed average | one combined model | 77.59 | not published |
| Early warning (past transfers only) | 1 | 57.99 | not published |

The GNNs score each test transfer with the whole test window in view, so they show how well laundering can be
recognised, not how early. The early-warning model is the one that could have raised its alerts at the time. Per-seed
scores, ring recall, the earliness replay and the ablations are in [docs/results.md](docs/results.md).

![MuleNet early-warning page: catch rate, time to first alert and the alert replay](docs/img/early-warning.png)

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

Open http://localhost:3000. The API listens on 127.0.0.1:8000. `node scripts/verify.mjs` runs every check CI runs.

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
15 minutes or more, while one with only the public dataset started within a minute. This needs a Kaggle account.

### Build the dashboard data

`ml/post/build.py` merges the runs, tunes each model's threshold on the validation days, averages the MEGA-PNA seeds,
scores accounts, extracts rings and writes the Parquet files the dashboard reads:

```sh
python -m ml.post.build --runs <runs dir> --raw HI-Small_Trans.csv --patterns HI-Small_Patterns.txt \
  --cache <processed_cache> --out <artifacts dir>
```

`processed_cache` is the trainer's preprocessed graph, saved by `ml/kaggle/calibrate.py`. The CSV and pattern files
come from the Kaggle dataset above.

### Build the early-warning model

Takes about four minutes on a laptop CPU and adds the early-warning files to the same folder:

```sh
python -m ml.early.build <artifacts dir>
MULENET_ARTIFACTS=<artifacts dir> node scripts/dev.mjs
```

With `--out <dir>`, the options `--same-minute` and `--drop pay_format,pay_cur` write the ablations in
[docs/results.md](docs/results.md) to another folder.

## How it works

```mermaid
flowchart LR
  A[AMLworld HI-Small CSV] --> B[Kaggle T4 runs<br/>ml/kaggle/train.py]
  B --> C[Per-edge val/test scores<br/>plus checkpoints]
  C --> D[ml/post/build.py<br/>thresholds, ensemble, rings]
  P[Laundering patterns file] --> D
  D --> E[Parquet + metrics.json]
  E --> X[ml/early/build.py<br/>past-only features, LightGBM,<br/>earliness replay, early rings]
  X --> E
  E --> F[FastAPI + DuckDB<br/>app/backend]
  F --> G[Next.js dashboard<br/>app/frontend]
```

- `ml/megagnn` is MEGA-GNN-TMLR, vendored with patches that export every edge's validation and test score and save a
  checkpoint at every evaluation ([PATCHES.md](ml/megagnn/PATCHES.md)).
- The split is by time, as in the papers, so every model is scored on days it never trained on.
- The early-warning features are counts, sums, fan-in, fan-out, pass-through, pair history, cycles and scatter-gather
  over the previous 6, 24 and 72 hours. Tests check that later transfers, and other transfers in the same minute, never
  change a transfer's features.
- The replay walks the test days in time order and records when each known laundering pattern is first alerted, for
  alerts sent at once, hourly, daily, or at the end of the window.
- The dashboard reads the saved predictions. Its one write path is the case log, kept in a local SQLite file.

## Documentation

- [docs/design.md](docs/design.md): design, decisions and success criteria
- [docs/early-warning.md](docs/early-warning.md): the early-warning model, replay, rings, cases and their API
- [docs/results.md](docs/results.md): full results, including earliness and ablations
- [docs/design-review.md](docs/design-review.md): the review of the design and how each point was resolved
- [docs/research-report.md](docs/research-report.md): the research on IBM's papers, the dataset and free GPU limits
- [app/README.md](app/README.md): running the dashboard and its settings

## Limitations

- AMLworld is synthetic. Nothing here has been tested on real bank data, and it is not fit for real AML decisions.
- The dashboard has no login and is meant for one analyst on one machine. See [SECURITY.md](SECURITY.md).
- Every laundering pattern that starts in the HI-Small test days opens with an ACH transfer, and outside the dense tail
  ACH transfers are 0.6% to 0.8% laundering against 0.04% or less for every other payment format; 4,483 of the 5,177
  laundering transfers in HI-Small (87%) are ACH. The payment format is the early-warning
  model's strongest feature (30% of its gain), so its alerts on a pattern's first transfer measure what this generator
  makes detectable, not how a real ring would look. The ablation without it is in [docs/results.md](docs/results.md).
- Only HI-Small was run. Multi-PNA+EU has 2 seeds where the design asked for 3, so the dashboard marks it preliminary.
- The MEGA-PNA runs stopped at the time budget each session was given (10.5 or 11.25 hours, inside Kaggle's 12-hour
  limit) after 92 to 99 of 210 epochs. Their best validation epochs were 27 to 43, well before the stop.
- The test days end with a dense run of laundering from 11 Sep (1,108 transfers, 655 laundering). Without it the
  4-seed average scores 65.95 F1 and the early-warning model 40.73. [docs/results.md](docs/results.md) gives both.
- The ring watchlist ranks unalerted accounts by personalized PageRank and does worse than listing a ring's direct
  neighbours on this data.
- The dataset's licence is set on its Kaggle page and is separate from this repo's.

## Contributing and citation

See [CONTRIBUTING.md](CONTRIBUTING.md). To cite MuleNet, use [CITATION.cff](CITATION.cff) (GitHub's "Cite this
repository" button gives APA and BibTeX), and cite the IBM papers below.

## Credits and licence

Built by B Sujan Kumar and Apeksha Sanjay Hudali, who ran the second Kaggle account's training.

The models come from IBM Research's Multi-GNN (arXiv 2306.11586) and MEGA-GNN (arXiv 2412.00241). The data is IBM's
AMLworld, from "Realistic Synthetic Financial Transactions for Anti-Money Laundering Models" (NeurIPS 2023).
`ml/megagnn` keeps its own MIT licence and notice.

MuleNet is released under the [MIT licence](LICENSE).
