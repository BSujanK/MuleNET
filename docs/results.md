# Results

All figures are on AMLworld HI-Small, split by time as in the papers:

| Split | Days (2022, UTC) | Transfers | Laundering |
|---|---|---|---|
| Train | 1 to 6 Sep | 3,248,921 | 2,530 |
| Validation | 7 to 8 Sep | 965,524 | 1,036 |
| Test | 9 to 18 Sep | 863,900 | 1,611 |

F1 is for the laundering class, as a percentage. "Cut-off 0.5" flags a transfer when its probability is above 0.5.
"Tuned" uses a threshold chosen on the validation days only. The test days were never used to choose anything.

## Per model

Mean ± sample standard deviation over seeds. The 4-seed average is one model, so it has no spread.

| Model | Seeds | F1, cut-off 0.5 | F1, tuned | F1 without the tail | Precision | Recall | PR-AUC | Published F1 |
|---|---|---|---|---|---|---|---|---|
| Multi-PNA+EU | 2 | 68.40 ± 1.54 | 70.36 ± 1.75 | 54.64 ± 1.74 | 0.674 | 0.695 | 0.700 | 68.16 ± 2.65 |
| MEGA-PNA | 4 | 75.98 ± 1.33 | 76.84 ± 0.68 | 63.91 ± 1.40 | 0.791 | 0.732 | 0.757 | 74.01 ± 1.55 |
| MEGA-PNA, 4-seed average | 4 | 77.59 | 77.48 | 65.95 | 0.820 | 0.736 | 0.765 | none |

Published figures: Multi-GNN, AAAI 2024 (arXiv 2306.11586), Table 2; MEGA-GNN, TMLR (arXiv 2412.00241), Table 16.

The 4-seed average takes the mean of the four MEGA-PNA probabilities for each transfer. Its validation-tuned
threshold came out at 0.49 and scored slightly lower on test than the plain 0.5 cut-off. Both figures are reported as
they came out.

## Per seed

| Model | Seed | Epochs run | Best epoch | Val F1 | Test F1, cut-off 0.5 | Test F1, tuned | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|---|---|---|---|
| Multi-PNA+EU | 18 | 250 of 250 | 191 | 60.13 | 67.31 | 69.13 | 0.652 | 0.696 | 0.686 |
| Multi-PNA+EU | 42 | 250 of 250 | 249 | 63.03 | 69.48 | 71.60 | 0.696 | 0.694 | 0.713 |
| MEGA-PNA | 0 | 99 of 210 | 43 | 67.18 | 76.37 | 77.42 | 0.793 | 0.736 | 0.763 |
| MEGA-PNA | 1 | 99 of 210 | 27 | 67.53 | 76.94 | 77.34 | 0.812 | 0.731 | 0.755 |
| MEGA-PNA | 18 | 92 of 210 | 31 | 67.20 | 76.57 | 76.66 | 0.812 | 0.724 | 0.762 |
| MEGA-PNA | 42 | 92 of 210 | 31 | 65.64 | 74.02 | 75.96 | 0.745 | 0.736 | 0.748 |

The Multi-PNA+EU seeds ran in two Kaggle sessions: 124 epochs, then a second session that loaded the epoch-123
checkpoint and finished at 250. The MEGA-PNA seeds stopped at the wall-clock budget each session was given: 10.5 hours for seeds 18 and 42, 11.25
hours for seeds 0 and 1.
Their validation F1 had peaked 50 or more epochs before that.

## Mule rings

Ring metrics are for the 4-seed average. An account is alerted when it is in the top 1% by risk (3,546 accounts).
Of the dataset's 370 laundering patterns, 183 have transfers in the test days.

| Measure | With the tail | Without the tail |
|---|---|---|
| A: at least half of a pattern's accounts alerted | 175 of 183 (95.6%) | 168 of 174 (96.6%) |
| B: at least one of a pattern's transfers in the top 0.1% | 123 of 183 (67.2%) | 167 of 174 (96.0%) |
| Share of alerted accounts that are known laundering accounts | 39.0% | |

Alerted accounts form 180 connected rings in the dashboard.

## The tail

From 11 Sep 2022 00:00 UTC the test days hold 1,108 transfers, 655 of them laundering: 41% of the test laundering in
0.13% of the test transfers. Scores with and without it are both given above. Under measure B the tail takes 506 of
the 864 places in the top 0.1%, which is why B rises from 67.2% to 96.0% when the tail is removed.

## Success criteria

The design set four criteria before any results (`docs/design.md` §6). Its rule M2 makes them formally not evaluable
with fewer than 3 complete seeds, and no model has 3: Multi-PNA+EU has 2 complete seeds, and all 4 MEGA-PNA seeds were
cut short. Read against the runs that exist:

| Criterion | Outcome |
|---|---|
| MEGA-PNA test F1 ≥ 70, mean over ≥ 3 seeds | 75.98 over 4 seeds, all stopped early by the time budget |
| Multi-PNA+EU ≥ 64 mean | 68.40 over 2 complete seeds |
| MEGA-PNA beats Multi-PNA+EU by more than the larger standard deviation | by 7.58 points, against 1.54 |
| Ring recall B reported for the best model | 67.2% with the tail, 96.0% without |

The two models are not compared at the same share of their configured epochs: MEGA-PNA ran 44% to 47% of its 210,
Multi-PNA+EU all 250.

## Before and after the second training round

| Model | After round 1 | After round 2 |
|---|---|---|
| Multi-PNA+EU | 63.73 ± 5.06 (2 seeds, stopped at 124 of 250 epochs) | 68.40 ± 1.54 (2 seeds, 250 epochs) |
| MEGA-PNA | 75.30 ± 1.81 (2 seeds) | 75.98 ± 1.33 (4 seeds) |
| MEGA-PNA average | 76.63 (2 seeds) | 77.59 (4 seeds) |
