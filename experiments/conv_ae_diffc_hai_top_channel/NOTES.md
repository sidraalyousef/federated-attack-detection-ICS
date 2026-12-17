# Which channels set the HAI alarm threshold? (post-hoc diagnostic, 17 Dec 2026)

**Post-hoc: run after the frozen HAI results were seen. Not a test result.** Uses HAI normal data only: no test rows, no labels.

**Setup.** Each client's validation slice is scored with the frozen psb rule, and the channel with the largest ratio is counted in the seconds above the 99th percentile. Seeds 0-2, 4 clients.

**Weights were retrained.** The weights of the original runs were not available, so `central` and `pers3` (FedAvg 20x1 + SWA, then 3 epochs per client) were retrained with the frozen recipe. FedAvg ran in-process, not through Flower. Mean threshold over seeds, against the registry:

| model | client | here | original run |
|---|---|---|---|
| central | H1 | 9589 | 10266 |
| central | H2 | 7287 | 9271 |
| central | H3 | 3279 | 2360 |
| central | H4 | 3553 | 3491 |
| pers3 | H1 | 1335 | 1182 |
| pers3 | H2 | 1226 | 1610 |
| pers3 | H3 | 448 | 464 |
| pers3 | H4 | 532 | 535 |

## Finding

- Difference channels set the score in 98% (`central`) and 100% (`pers3`) of the hot seconds (3,960 per model).
- They are mostly differences of setpoints and other signals that change in steps: x1002_07, x1002_08, x1001_05, x1003_18, P2_AutoSD, P4_HT_PS, P4_ST_PS, P1_PP04SP.
- Their median error is about 1e-6 to 1e-4, against about 2.5e-3 for a typical raw channel. When a setpoint moves, error / median jumps into the thousands.
- The hot seconds come from only 2-8 separate events per client, so a few setpoint changes fix the threshold.

## Without the difference channels (seed 0, same trained model, raw channels only)

| client | central, all | central, raw only | pers3, all | pers3, raw only |
|---|---|---|---|---|
| H1 | 8319 | 53 | 1552 | 33 |
| H2 | 6246 | 33 | 933 | 40 |
| H3 | 2834 | 51 | 412 | 42 |
| H4 | 3112 | 38 | 514 | 66 |

Bar strength 1.0 instead of 0.25 (all channels) only lowers it to 1097-4662 (central) and 95-727 (pers3).

## Limits

- This shows what sets the threshold, not that fixing it would catch more attacks. That was not tested.
- "Raw only" drops channels from the score of the same model. It is not a retrained psb model.
- The logged `central` thresholds differ from the retrained ones by up to about 3x for single runs (H3 seed 1: 2947 here, 956 logged).

Files: `summary.csv` (per model, seed, client), `channels.csv` (per channel). Script: `experiments/conv_ae_diffc_hai_top_channel.py`.
