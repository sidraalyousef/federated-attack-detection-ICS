# Median floor on HAI 23.05 test data (POST-HOC, 17 Dec 2026)

**Not part of the frozen HAI test.** Run after the frozen results were seen. The headline stays `conv_ae_diffc_hai/RESULTS.md`. HAI is a development set for anything built on this.

Fixed before running: c = 0.3 (chosen on SWaT C1), four variants, each run once per seed, all reported. `raw` leaves the difference channels out of the score only (same model). Models were retrained with the frozen recipe because the original weights were not available; c = 0 / all is the frozen rule and gives F1 0.216 (central) and 0.265 (pers3), against 0.216 and 0.271 in the original runs.

## test1 + test2 (52 attacks), mean over seeds 0-2

| model | scored channels | c | F1 | Prec | Rec | FPR % | AUROC | AUPR | eTaPR F1 | attacks | +15 min | false ev/day |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| central | all | 0.0 | 0.216 ± 0.005 | 0.326 | 0.162 | 1.39 | 0.704 | 0.199 | 0.131 | 11.3 | 14.0 | 14.8 |
| central | all | 0.3 | 0.308 ± 0.006 | 0.404 | 0.250 | 1.54 | 0.716 | 0.275 | 0.164 | 16.3 | 20.0 | 15.5 |
| central | raw | 0.0 | 0.299 ± 0.111 | 0.297 | 0.356 | 5.16 | 0.682 | 0.276 | 0.200 | 22.0 | 26.0 | 19.6 |
| central | raw | 0.3 | 0.378 ± 0.053 | 0.480 | 0.333 | 1.92 | 0.691 | 0.316 | 0.210 | 18.3 | 24.3 | 16.3 |
| pers3 | all | 0.0 | 0.265 ± 0.024 | 0.324 | 0.240 | 2.50 | 0.673 | 0.214 | 0.135 | 12.7 | 16.7 | 15.2 |
| pers3 | all | 0.3 | 0.174 ± 0.001 | 0.112 | 0.387 | 12.74 | 0.687 | 0.235 | 0.169 | 24.0 | 29.3 | 12.0 |
| pers3 | raw | 0.0 | 0.170 ± 0.017 | 0.106 | 0.429 | 15.36 | 0.642 | 0.223 | 0.122 | 24.7 | 29.0 | 17.7 |
| pers3 | raw | 0.3 | 0.177 ± 0.011 | 0.113 | 0.407 | 13.41 | 0.646 | 0.214 | 0.144 | 21.7 | 26.7 | 12.8 |
| fedavg | all | 0.0 | 0.280 ± 0.004 | 0.396 | 0.217 | 1.38 | 0.683 | 0.229 | 0.138 | 11.0 | 15.0 | 13.9 |
| fedavg | all | 0.3 | 0.178 ± 0.001 | 0.115 | 0.398 | 12.81 | 0.683 | 0.266 | 0.175 | 25.0 | 30.3 | 15.0 |
| fedavg | raw | 0.0 | 0.182 ± 0.003 | 0.117 | 0.408 | 12.87 | 0.619 | 0.249 | 0.144 | 22.3 | 26.0 | 11.6 |
| fedavg | raw | 0.3 | 0.181 ± 0.002 | 0.117 | 0.399 | 12.56 | 0.617 | 0.243 | 0.140 | 20.3 | 25.7 | 10.8 |

## test1 (14 attacks)

| model | scored channels | c | F1 | Prec | Rec | FPR % | AUROC | AUPR | eTaPR F1 | attacks | +15 min | false ev/day |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| central | all | 0.0 | 0.127 ± 0.009 | 0.456 | 0.074 | 0.52 | 0.853 | 0.237 | 0.168 | 3.0 | 3.0 | 5.7 |
| central | all | 0.3 | 0.131 ± 0.019 | 0.469 | 0.076 | 0.50 | 0.895 | 0.365 | 0.181 | 5.0 | 5.3 | 3.4 |
| central | raw | 0.0 | 0.498 ± 0.084 | 0.653 | 0.419 | 1.40 | 0.822 | 0.474 | 0.410 | 8.3 | 9.3 | 15.3 |
| central | raw | 0.3 | 0.501 ± 0.101 | 0.665 | 0.423 | 1.36 | 0.820 | 0.477 | 0.388 | 8.3 | 9.3 | 14.7 |
| pers3 | all | 0.0 | 0.125 ± 0.011 | 0.528 | 0.071 | 0.37 | 0.828 | 0.249 | 0.174 | 3.0 | 3.0 | 3.4 |
| pers3 | all | 0.3 | 0.281 ± 0.004 | 0.618 | 0.182 | 0.66 | 0.849 | 0.340 | 0.365 | 8.0 | 8.0 | 3.4 |
| pers3 | raw | 0.0 | 0.380 ± 0.031 | 0.423 | 0.345 | 2.76 | 0.735 | 0.335 | 0.276 | 7.3 | 9.3 | 32.2 |
| pers3 | raw | 0.3 | 0.373 ± 0.041 | 0.403 | 0.347 | 3.01 | 0.733 | 0.329 | 0.286 | 7.7 | 10.0 | 33.9 |
| fedavg | all | 0.0 | 0.120 ± 0.003 | 0.505 | 0.068 | 0.39 | 0.773 | 0.234 | 0.170 | 3.0 | 3.0 | 4.0 |
| fedavg | all | 0.3 | 0.303 ± 0.002 | 0.607 | 0.202 | 0.77 | 0.774 | 0.325 | 0.406 | 9.0 | 9.0 | 3.4 |
| fedavg | raw | 0.0 | 0.376 ± 0.021 | 0.442 | 0.340 | 2.75 | 0.634 | 0.307 | 0.250 | 7.0 | 9.0 | 27.7 |
| fedavg | raw | 0.3 | 0.357 ± 0.019 | 0.401 | 0.336 | 3.25 | 0.633 | 0.300 | 0.232 | 7.0 | 9.3 | 30.0 |

## test2 (38 attacks)

| model | scored channels | c | F1 | Prec | Rec | FPR % | AUROC | AUPR | eTaPR F1 | attacks | +15 min | false ev/day |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| central | all | 0.0 | 0.239 ± 0.005 | 0.314 | 0.193 | 1.60 | 0.666 | 0.213 | 0.121 | 8.3 | 11.0 | 16.9 |
| central | all | 0.3 | 0.349 ± 0.003 | 0.399 | 0.311 | 1.78 | 0.661 | 0.302 | 0.163 | 11.3 | 14.7 | 18.3 |
| central | raw | 0.0 | 0.259 ± 0.112 | 0.254 | 0.333 | 6.03 | 0.638 | 0.266 | 0.148 | 13.7 | 16.7 | 20.6 |
| central | raw | 0.3 | 0.339 ± 0.075 | 0.428 | 0.301 | 2.05 | 0.645 | 0.287 | 0.149 | 10.0 | 15.0 | 16.6 |
| pers3 | all | 0.0 | 0.295 ± 0.037 | 0.315 | 0.300 | 2.99 | 0.658 | 0.245 | 0.130 | 9.7 | 13.7 | 17.9 |
| pers3 | all | 0.3 | 0.165 ± 0.001 | 0.101 | 0.459 | 15.52 | 0.661 | 0.282 | 0.121 | 16.0 | 21.3 | 14.0 |
| pers3 | raw | 0.0 | 0.148 ± 0.012 | 0.088 | 0.458 | 18.25 | 0.632 | 0.250 | 0.068 | 17.3 | 19.7 | 14.4 |
| pers3 | raw | 0.3 | 0.153 ± 0.006 | 0.094 | 0.429 | 15.80 | 0.637 | 0.251 | 0.076 | 14.0 | 16.7 | 7.9 |
| fedavg | all | 0.0 | 0.318 ± 0.005 | 0.388 | 0.269 | 1.61 | 0.673 | 0.259 | 0.133 | 8.0 | 12.0 | 16.2 |
| fedavg | all | 0.3 | 0.167 ± 0.001 | 0.102 | 0.467 | 15.58 | 0.676 | 0.313 | 0.123 | 16.0 | 21.3 | 17.7 |
| fedavg | raw | 0.0 | 0.159 ± 0.006 | 0.097 | 0.432 | 15.20 | 0.617 | 0.279 | 0.094 | 15.3 | 17.0 | 7.9 |
| fedavg | raw | 0.3 | 0.159 ± 0.001 | 0.098 | 0.421 | 14.70 | 0.613 | 0.280 | 0.086 | 13.3 | 16.3 | 6.4 |

## Per client: F1 / FPR % / attacks caught (of 14, 17, 6, 15)

| model | scored | c | H1 | H2 | H3 | H4 |
|---|---|---|---|---|---|---|
| central | all | 0.0 | 0.127 / 0.52 / 3.0 | 0.037 / 1.27 / 1.7 | 0.003 / 1.97 / 1.0 | 0.449 / 1.53 / 5.7 |
| central | all | 0.3 | 0.131 / 0.50 / 5.0 | 0.077 / 1.56 / 3.0 | 0.148 / 1.99 / 2.0 | 0.581 / 1.77 / 6.3 |
| central | raw | 0.0 | 0.498 / 1.40 / 8.3 | 0.101 / 7.11 / 5.3 | 0.000 / 3.31 / 0.0 | 0.458 / 7.77 / 8.3 |
| central | raw | 0.3 | 0.501 / 1.36 / 8.3 | 0.115 / 0.76 / 3.3 | 0.000 / 0.36 / 0.0 | 0.486 / 5.12 / 6.7 |
| pers3 | all | 0.0 | 0.125 / 0.37 / 3.0 | 0.059 / 1.60 / 2.7 | 0.002 / 1.82 / 1.0 | 0.490 / 5.64 / 6.0 |
| pers3 | all | 0.3 | 0.281 / 0.66 / 8.0 | 0.098 / 1.59 / 3.0 | 0.168 / 1.55 / 1.0 | 0.173 / 44.21 / 12.0 |
| pers3 | raw | 0.0 | 0.380 / 2.76 / 7.3 | 0.100 / 6.15 / 5.3 | 0.016 / 2.13 / 0.3 | 0.163 / 47.36 / 11.7 |
| pers3 | raw | 0.3 | 0.373 / 3.01 / 7.7 | 0.097 / 1.37 / 3.3 | 0.017 / 2.07 / 0.3 | 0.167 / 44.76 / 10.3 |
| fedavg | all | 0.0 | 0.120 / 0.39 / 3.0 | 0.057 / 1.45 / 2.3 | 0.001 / 1.72 / 0.7 | 0.566 / 1.65 / 5.0 |
| fedavg | all | 0.3 | 0.303 / 0.77 / 9.0 | 0.105 / 1.56 / 3.0 | 0.167 / 1.62 / 1.0 | 0.175 / 44.37 / 12.0 |
| fedavg | raw | 0.0 | 0.376 / 2.75 / 7.0 | 0.124 / 0.64 / 4.0 | 0.000 / 1.76 / 0.0 | 0.171 / 43.99 / 11.3 |
| fedavg | raw | 0.3 | 0.357 / 3.25 / 7.0 | 0.106 / 0.53 / 3.0 | 0.000 / 0.49 / 0.0 | 0.169 / 43.89 / 10.3 |

## What this shows

- **Centralized improves.** With the floor, F1 goes 0.216 -> 0.308 and attacks 11.3 -> 16.3 at nearly the same FPR. F1 is higher on all 3 seeds.
- **FedAvg + pers 3 (the frozen recipe) gets worse overall:** more attacks (12.7 -> 24.0), but FPR 2.5% -> 12.7% and F1 0.265 -> 0.174.
- **That damage is almost all H4.** H4's FPR is 44%; H1-H3 stay at 0.7-1.6%. On seed 0, P2_ManualSD sets 97% of H4's false-alarm seconds. It sits near 0.98 in H4's training recording and drops to 0 for about the last 9 h of H4's test piece. Online fine-tuning then stops, because almost every window is above the threshold.
- **Personalisation is not the main cause.** Plain FedAvg (run afterwards to test this) floods H4 the same way: FPR 12.8%, F1 0.178, H4 alone 44%. See the section below.
- H4's extra attacks under pers3 (6.0 -> 12.0) are partly an artefact: an alarm that stays on for hours overlaps every attack in that period.
- AUROC moves little (about 0.64-0.72 for every variant), so the detector is still weak on HAI.

## Why H4 floods under FedAvg but not under centralized

P2_ManualSD is below 0.1 in 17% of H1's and 46% of H3's training seconds, and never in H2's or H4's. In the last hours of H4's test it is 0. Median reconstruction error of that channel there (seeds 0 / 1 / 2), and its score divided by the alarm threshold (above 1 = alarm), at c = 0.3 and before any online fine-tuning:

| model | error | score / threshold |
|---|---|---|
| central | 0.16 / 0.02 / 0.03 | 0.04 / 0.17 / 0.01 |
| fedavg | 0.72 / 0.69 / 0.69 | 1.18 / 0.97 / 1.43 |
| pers3 | 1.10 / 1.12 / 1.00 | 5.54 / 7.27 / 10.47 |

The pooled model learned this operating state from H1 and H3. The averaged model mostly did not, although those two clients trained on it, and personalisation on H4 pushes the error up further. So the likely cause is that FedAvg did not pass on a normal state that only some clients had seen. At c = 0 the very high threshold hid this.

Not separated: FedAvg here takes far fewer sequential optimiser steps than centralized training, so plain undertraining could explain part of it.

## Limits

Post-hoc, 3 seeds, one value of c. Local-only was not run. The plain FedAvg rows were added after the central and pers3 rows had been seen. Do not drop P2_ManualSD by hand: that choice would come from the test data.

Script: `experiments/conv_ae_diffc_hai_floor.py`. Data: `runs.csv`.
