# Centralized version 2 on WADI.A1 (18 Dec 2026)

A second generalization test, on a plant similar to SWaT. The recipe is frozen
(`conv_ae_central_dev/NOTES.md`, "Selected setup for version 2"); nothing was tuned on WADI.

## Data

- WADI.A1 (Oct 2017): `WADI_14days.csv` (normal) and `WADI_attackdata.csv` (9-11 Oct, no label column).
- Labels come from iTrust's `attack_description.xlsx`: 14 intervals (attacks 3 and 4 overlap and are
  merged), 9,985 attack seconds out of 172,801 (5.78%). This matches the count other papers report.
  Attack 7 runs to 15:00:32 (its 2MV003 part); TranAD's public label file stops at 14:59:55 and also
  misses attacks 13 and 14.
- Cleaning (`src/data_loaders/wadi.py`): drop 4 empty columns, forward-fill the few gaps, drop the first
  6 h of the normal file, split 85/15 in time, drop 30 channels that are constant in train, min-max on
  train. D1m keeps 59 of 66 difference channels, so the model sees 151 channels (92 raw + 59 differences).
- The train-only constant rule drops 2_MCV_007_CO, 1_P_006_STATUS and 2_PIC_003_SP. These are the tags
  attacked directly in attacks 8, 9, 11, 12 and 13, so those attacks can only show up through other sensors.

## Run 1: all channels (seed 0, `all_channels/`)

F1 0.053, FPR 26.5%, AUROC 0.521, 4/14 attacks. 2B_AIT_002_PV reads 8.5-38.8 in the normal file but sits
at ~8,100 for 55% of the attack file, whether or not an attack is running (a sensor fault). It set 43,190
of the alarms.

## Run 2: 2B_AIT_002_PV excluded (POST-HOC, seeds 0-2)

The exclusion was decided after run 1, like SWaT's P201/P403. AnomalyBERT drops the same column
("out-of-range values in the test set").

| | mean | std |
|---|---|---|
| point F1 | 0.136 | 0.004 |
| precision | 0.336 | 0.046 |
| recall | 0.086 | 0.000 |
| FPR | 1.1% | 0.2% |
| AUROC | 0.729 | 0.020 |
| AUPRC | 0.203 | 0.013 |
| eTaPR F1 | 0.080 | 0.004 |
| PA F1 (do not compare as headline) | 0.349 | 0.009 |
| attacks caught (in window) | 2 / 14 | 0 |
| attacks caught (with grace) | 5.3 / 14 | 0.6 |
| false events per day | 18.0 | 1.9 |

- Caught in every seed: attack 7 (1AIT002 + 2MV003, ~99% of its seconds alarmed) and attack 3
  (2LIT002 + 1AIT001, ~7% of its seconds, first alarm after ~13 min). The other 12 are missed.
- The false alarms come mostly from 1_AIT_002_PV and the consumer-tank level switches (2_LS_*_AL/AH).

## Context

- Alarm on every second: F1 0.109. Random score (CARLA's table): F1 0.124.
- Published point F1 without point adjustment (Kim et al. 2022 via AnomalyBERT; CARLA 2023): USAD 0.232,
  LSTM-VAE 0.227 / 0.113, OmniAnomaly 0.223 / 0.228, THOC 0.130 / 0.158, MTAD-GAT 0.126, TranAD 0.113,
  DAGMM 0.121, GDN 0.569, AnomalyBERT 0.580. Most of those papers downsample to 10 s, so the comparison
  is approximate.
- Our own: SWaT C1 about 0.59, HAI test1 0.388 (D1m). WADI is the weakest of the three.

## Not done

- No 10 s downsampling: the recipe runs at 1 s with a 60 s window.
- No drift check. 2A_AIT_004_PV already shifts between train and validation (scaled mean 0.48 -> 0.02).
  A K-S check on train vs validation would find it without looking at the test set.

## Run 3: drift check (seeds 0-1; seed 2 was stopped)

Rule fixed before the run, normal data only: drop raw channels whose K-S statistic between train and
validation is above 0.5 (and their difference channels). There is a gap in the K-S values: none
between 0.4 and 0.5. It drops 8 analyzers: 1_AIT_001/003/004, 2A_AIT_001/003/004, 2B_AIT_003/004,
leaving 135 channels (84 raw + 51 differences).

    python -m experiments.conv_ae_wadi --seeds 0 1 2 --drift-ks 0.5 --tag _drift --save-scores

| seed | F1 | precision | recall | FPR | AUROC | AUPRC | attacks | false events/day |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.118 | 0.304 | 0.073 | 1.03% | 0.733 | 0.194 | 1/14 | 16.5 |
| 1 | 0.117 | 0.296 | 0.073 | 1.07% | 0.742 | 0.189 | 1/14 | 15.4 |

Slightly worse than run 2 (F1 0.136) with about the same AUROC: the drifting analyzers were not what
held the model back. It loses attack 3, whose target 1_AIT_001 is among the dropped channels.
The oracle-threshold check (rescoring run 2 with saved scores) was not run.

## Constant-channel rule, next to the model (seeds 0-2)

The train-only constant rule drops 2_MCV_007_CO, 1_P_006_STATUS and 2_PIC_003_SP, the tags attacked
directly in attacks 8, 9, 11, 12 and 13, so the model never sees them. `src/eval/constant_rule.py` adds a
separate, label-free rule: every channel that is constant in all normal data (train and validation; all
30 dropped channels qualify) must keep its normal value, and any second where one does not is an alarm.
It is reported as its own scorer and combined with the model (alarm if either fires), not folded into
the model. Run 2's models were rescored with `--save-scores` (no retraining; model numbers reproduce).

| scorer | point F1 | precision | recall | FPR | attacks | false events/day |
|---|---|---|---|---|---|---|
| model | 0.136 | 0.336 | 0.086 | 1.1% | 2/14 | 18.0 |
| rule | 0.471 | 0.936 | 0.315 | 0.1% | 7/14 | 0.0 |
| model + rule | 0.454 | 0.645 | 0.351 | 1.2% | 7/14 | 18.0 |

(means over 3 seeds; the rule is deterministic.)

- The rule catches attacks 8, 9, 11, 12, 13 within 0-37 s (via 2_MCV_007_CO, 1_P_006_STATUS,
  2_PIC_003_SP), and 3 and 7 via 1_MV_002_STATUS, a valve that never moves in normal data.
- Its 216 alarm seconds outside the labels all touch attacks (valves returning after an attack ends):
  no separate false event.
- With the late-alarm grace period, model + rule catches 9.3/14 (rule alone 7/14); AUROC 0.808 vs 0.729 (model).
- The model adds recall on attacks the rule already catches (3, 7), but no new attack inside the window, and it brings
  its 18 false events per day. On WADI the rule does most of the work.
- The same rule should be checked on HAI: P2_Emerg and P2_OnOff never change in normal data and change
  only during test2 attacks (see `src/data_loaders/hai.py`).

## Run 4 (planned): diffc S2 + SWA, pre-registered 19 Dec 2026

Written before any S2 run on WADI.

- **Why:** on 19 Dec the SWaT model was changed from version 2 back to diffc S2 + SWA (CONV_AE.md,
  Part 8.6: SWaT C2-C5 F1 0.852, FPR 1.10%, 20/23; whole file F1 0.816, 27.2/35). Version 2's
  floor and D1m were added for HAI, which is no longer part of the project.
- **Recipe, unchanged from SWaT:** all raw channels, lag-10 differences for measured levels and
  flows only, ConvAE + SWA (20 epochs), window 60 s, psb at bar strength 0.25, NO median floor,
  NO D1m, online fine-tuning every 6 h. Seeds 0-2, 3 threads.
- **S2 on WADI (hand mapping, domain knowledge):** SWaT's S2 picks LIT/FIT by tag name. On WADI
  the same meaning, "every measured tank level and flow", gives 15 channels: level transmitters
  1_LT_001, 2_LT_001, 2_LT_002, 3_LT_001; flow transmitters 1_FIT_001, 2_FIT_001, 2_FIT_002,
  2_FIT_003, 3_FIT_001; and the measured flow of each consumer-line controller
  2_FIC_101 ... 2_FIC_601 (all _PV). Controller outputs (_CO), setpoints (_SP), totalisers (FQ)
  and actuators get none, as on SWaT. The alternative (only tags named LT or FIT, 9 channels)
  was considered and not chosen.
- **Not a fully clean test:** other variants (version 2, 10 s down-sampling, augmentation) were
  already run on WADI. S2 itself was chosen on SWaT only.
- Command: `python -m experiments.conv_ae_wadi --diff-rule S2 --seeds 0 1 2`
