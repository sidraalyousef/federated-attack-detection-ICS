# Median floor for the psb rule, chosen on SWaT C1 (17 Dec 2026)

**Development result, post-hoc to the frozen HAI test.** The idea came from looking at HAI's thresholds; the value was chosen on SWaT C1 only. C2-C5 was not scored, and no HAI test data was used.

Rule tested: `error / max(own 24 h median, floor)`, with `floor = c x (median over channels of each channel's median validation error)`. Grid, pass rule and "largest passing c" were written in the script before any result.

## C1, diffc_D1 + SWA, mean over seeds 0-4 (12 attacks)

| c | F1 | Prec | Rec | FPR % | AUPR | eTaPR F1 | attacks | false ev/day | threshold | pass |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 (current) | 0.493 | 0.558 | 0.444 | 2.37 | 0.515 | 0.343 | 8.0 | 25.8 | 225 | - |
| 0.01 | 0.493 | 0.558 | 0.444 | 2.37 | 0.514 | 0.343 | 8.0 | 25.8 | 225 | yes |
| 0.03 | 0.493 | 0.559 | 0.444 | 2.37 | 0.509 | 0.342 | 8.0 | 25.8 | 225 | yes |
| 0.1 | 0.508 | 0.603 | 0.441 | 1.95 | 0.522 | 0.365 | 8.0 | 23.3 | 173 | yes |
| **0.3** | **0.593** | 0.618 | 0.573 | 2.46 | 0.559 | 0.433 | 8.2 | 26.0 | 92 | **yes, picked** |
| 1.0 | 0.507 | 0.413 | 0.658 | 6.33 | 0.575 | 0.394 | 9.6 | 16.3 | 45 | no (FPR) |

F1 per seed, c = 0 -> 0.3: 0.459 -> 0.623, 0.557 -> 0.519, 0.487 -> 0.629, 0.451 -> 0.574, 0.512 -> 0.621. Better on 4 of 5 seeds; seed 1 is worse (its FPR goes from 2.60% to 3.94%).

## What c does to HAI's thresholds (normal validation data only, FedAvg + pers 3 retrained, mean of seeds 0-2)

| c | H1 | H2 | H3 | H4 |
|---|---|---|---|---|
| 0 | 1342 | 1220 | 448 | 536 |
| 0.3 | 130 | 106 | 87 | 68 |
| 1.0 | 53 | 43 | 38 | 43 |

At c = 0.3 the thresholds fall about 5 to 12 times, but difference channels still set them in 100% of the hot seconds on H1-H3 (76% on H4). The floor reduces the problem; it does not remove it.

## Limits

- C1 only, and C1 is a noisy development client. The gain is mostly more seconds flagged inside attacks (recall 0.44 -> 0.57), not more attacks caught (8.0 -> 8.2).
- 0.3 is the best of a coarse grid and the neighbours are clearly worse, so the size of the gain is probably optimistic.
- Only centralized diffc_D1 was tested, not psb, FedAvg or pers 3.
- Run with torch 1.12.1 / Python 3.10 and a faster rolling median (checked identical on random data). c = 0 reproduces the saved C1 runs (F1 within 0.0001 for every seed).

Script: `experiments/conv_ae_diffc_floor.py`. Data: `runs_C1.csv`, `summary_C1.csv`.
