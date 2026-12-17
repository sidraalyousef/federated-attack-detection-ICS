# Centralized detector, version 2: development log

Dev sets: SWaT C1 and HAI test1 (H1). HAI test2 and SWaT C2-C5 are not scored here. They were both looked at in earlier work, so the final run on them will not be fully clean. The selection rule is in `experiments/conv_ae_central_dev.py` and was fixed before any result.

## Step 1: which channels get a difference channel (17 Dec 2026)

All rows: centralized ConvAE + SWA, median floor c = 0.3, mean over seeds 0-2.

| option | data | channels | F1 | Prec | Rec | FPR % | AUROC | AUPR | eTaPR F1 | attacks | false ev/day |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D1 (baseline) | SWaT C1 | 68 | 0.590 | 0.606 | 0.580 | 2.65 | 0.822 | 0.563 | 0.437 | 8.3/12 | 27.2 |
| D1m | SWaT C1 | 68 | same as D1: the rule drops no channel | | | | | | | | |
| none | SWaT C1 | 43 | 0.543 | 0.598 | 0.499 | 2.23 | 0.827 | 0.552 | 0.378 | 6.0/12 | 20.9 |
| D1 (baseline) | HAI test1 | 126 | 0.131 | 0.469 | 0.076 | 0.50 | 0.895 | 0.365 | 0.181 | 5.0/14 | 3.4 |
| **D1m** | HAI test1 | 116 | 0.388 | 0.690 | 0.270 | 0.71 | 0.912 | 0.437 | 0.497 | 10.7/14 | 1.1 |
| none | HAI test1 | 66 | 0.650 | 0.719 | 0.593 | 1.36 | 0.860 | 0.586 | 0.491 | 9.7/14 | 8.5 |

D1m = differences only for channels that move in at least 1% of normal training seconds. On HAI it drops P1_PCV02D, P1_PP04SP, P2_AutoSD, P2_ManualSD, P4_HT_PS, P4_ST_PS, x1001_05, x1002_07, x1002_08 and x1003_18.

**Picked by the rule: D1m.** `none` has the higher average F1 (0.596 vs 0.489) but is not eligible: its SWaT C1 F1 is 0.048 below the baseline, and the limit is 0.02.

**Notes**
- `none` wins on point F1 on HAI because it flags more seconds inside the attacks it catches. D1m catches slightly more attacks, with fewer false events, and the eTaPR F1 is about equal.
- D1m cannot be validated on SWaT, because it changes nothing there. Its support comes from HAI test1 only (14 attacks).
- test1 is now a development set. These numbers are not test results.
- SWaT `none` uses the saved `psb_swa` weights of the weight-averaging experiment. HAI weights are in `outputs/` (gitignored).

## Step 2: how channel ratios become one score (17-18 Dec 2026)

Mean over seeds 0-2, floor c = 0.3. Average = mean of the two F1 scores. The plan (k in 1/3/5 without smoothing, then 10/30 s smoothing at the best k) and the rule were fixed before any step 2 result; the baseline is still D1 (SWaT F1 0.590, so the limit is 0.570).

| channels | top k | smooth s | SWaT C1 F1 | FPR % | attacks /12 | HAI test1 F1 | FPR % | eTaPR F1 | attacks /14 | false ev/day | average F1 | eligible |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **D1m** | 1 | 1 | 0.590 | 2.65 | 8.3 | 0.388 | 0.71 | 0.497 | 10.7 | 1.1 | 0.489 | **yes, stays picked** |
| D1m | 3 | 1 | 0.561 | 3.30 | 8.0 | 0.459 | 1.24 | 0.502 | 12.0 | 6.8 | 0.510 | no (SWaT F1, FPR) |
| D1m | 5 | 1 | 0.566 | 2.84 | 8.0 | 0.465 | 1.22 | 0.493 | 12.0 | 7.3 | 0.516 | no (SWaT F1) |
| D1m | 5 | 10 | 0.562 | 2.96 | 8.0 | 0.452 | 1.31 | 0.508 | 12.0 | 6.8 | 0.507 | no (SWaT F1) |
| D1m | 5 | 30 | 0.556 | 3.09 | 8.0 | 0.430 | 1.53 | 0.464 | 12.0 | 7.3 | 0.493 | no (SWaT F1, FPR) |
| none | 1 | 1 | 0.543 | 2.23 | 6.0 | 0.650 | 1.36 | 0.491 | 9.7 | 8.5 | 0.596 | no (SWaT F1) |
| none | 3 | 1 | 0.521 | 1.99 | 5.7 | 0.690 | 0.90 | 0.559 | 10.3 | 5.1 | 0.605 | no (SWaT F1) |
| none | 5 | 1 | 0.508 | 1.70 | 5.7 | 0.693 | 0.81 | 0.589 | 10.3 | 2.3 | 0.600 | no (SWaT F1) |
| none | 3 | 10 | 0.519 | 2.05 | 5.3 | 0.680 | 0.95 | 0.577 | 10.3 | 3.4 | 0.599 | no (SWaT F1) |
| none | 3 | 30 | 0.517 | 2.15 | 5.3 | 0.661 | 1.07 | 0.569 | 9.3 | 2.8 | 0.589 | no (SWaT F1) |

**Outcome: no change.** Averaging the top channels helps HAI and costs about the same small amount on SWaT. Smoothing does not raise F1 on either plant. D1m with the max stays the pick.

**Five-seed check on SWaT C1** (seeds 0-4, max, no smoothing): D1 F1 0.593 and 8.2 attacks, `none` F1 0.543 and 6.4 attacks. The gap from step 1 holds.

D1m with top 5 misses the SWaT limit by 0.005, far less than the seed-to-seed spread, so this is a close call. Tables: `runs_swat_step2.csv` (also has `none` seeds 3-4), `runs_hai_step2.csv`.

## Step 3: window length (18 Dec 2026)

D1m, max scoring, floor c = 0.3, mean over seeds 0-2. 32 s instead of the planned 30, because ConvAE needs a multiple of 4.

| window | SWaT C1 F1 | FPR % | eTaPR F1 | attacks /12 | false ev/day | HAI test1 F1 | FPR % | AUROC | eTaPR F1 | attacks /14 | false ev/day | average F1 | eligible |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **60 s** | 0.590 | 2.65 | 0.437 | 8.3 | 27.2 | 0.388 | 0.71 | 0.912 | 0.497 | 10.7 | 1.1 | 0.489 | **yes, stays picked** |
| 32 s | 0.487 | 1.78 | 0.311 | 10.0 | 38.5 | 0.388 | 0.69 | 0.927 | 0.505 | 11.3 | 14.1 | 0.437 | no (SWaT F1) |

**Outcome: no change.** The shorter window reaches more attacks (10.0 vs 8.3 on SWaT, 11.3 vs 10.7 on HAI) but covers less of each one on SWaT, and false events go up on both plants.

Control: the saved 60 s SWaT weights were trained with another torch version. Retraining 60 s seed 0 with the version used for 32 s gives F1 0.599 (saved weights: 0.623), so the version does not explain the gap.

Tables: `runs_swat_step3.csv` (with the control), `runs_hai_step3.csv`.

## Selected setup for version 2

Centralized ConvAE + SWA, 60 s window, differences from D1m, median floor c = 0.3, max over channels, no smoothing, the rest as in the frozen SWaT recipe. Tuning on SWaT C1 and HAI test1 ends here. Final check on SWaT C2-C5 and HAI test2: not run yet.
