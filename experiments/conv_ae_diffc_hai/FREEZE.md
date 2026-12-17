# HAI 23.05: frozen setup

Everything in this file was fixed before any HAI result was produced, and none of it is tuned on HAI. The code that runs it is the commit tagged `hai-freeze`. SWaT was the development set (`experiments/conv_ae_diffc_flower/RESULTS.md`); HAI is run once with the recipe as it stands.

## Recipe (unchanged from SWaT)

- Model: ConvAE `diffc_psb` + SWA, window 60 s, train stride 10, validation and test stride 1.
- Channels: the D1 rule, picked on SWaT C1 only. Every channel with more than 5 distinct values in the training data gets a lag-10 difference channel, computed inside each recording so no difference crosses a gap. On HAI that gives 66 sensors + 60 difference channels = 126 channels.
- Federated training: FedAvg, 20 rounds x 1 local epoch, server-side SWA over rounds 11-20, then 3 personalisation epochs per client (pers3, chosen by the fixed C1 rule on SWaT).
- Alarm rule and online fine-tuning: `psb` (each channel's error over its own 24 h rolling median, bar strength 0.25, threshold at the 99th percentile of the validation score) with fine-tuning every 6 h on windows below the threshold (at least 200 windows, 3 epochs, lr 1e-4, equal replay of training windows). `src/models/online.py` is not changed for HAI.
- Seeds 0, 1 and 2, with `--threads 3` and `OMP_NUM_THREADS=3`. Whether to add seeds 3-4 is decided before any HAI number is seen, not after.

## Runs

| Row | Command (`python -m ...`, add `--seed N`) | Role |
| :--- | :--- | :--- |
| Centralized (client-val) | `experiments.conv_ae_diffc_hai --centralized` | core |
| Local-only | `experiments.conv_ae_diffc_hai` | core |
| FedAvg | `experiments.conv_ae_diffc_hai_flower` | core |
| FedAvg + pers3 | `experiments.conv_ae_diffc_hai_flower --personalize-epochs 3 --global-weights <FedAvg run>/global_swa.pt` | core, headline FL recipe |
| Centralized (continuous) | `experiments.conv_ae_diffc_hai --continuous --central-weights <client-val run>/central_swa.pt` | reference, outside the per-client table |
| FedProx mu = 0.01 | `experiments.conv_ae_diffc_hai_flower --strategy fedprox --mu 0.01` | secondary, labelled as such; mu is not tuned |

The FedProx row is there because the HAI recordings drift from one to the next (`notebooks/03_hai_eda.ipynb`). On SWaT, Sid's three Flower FedProx seeds (S2 channels, commit 3c03b63) averaged F1 0.619 and FPR 12.04%, against 0.739 and 5.37% for FedAvg, and FedProx was never run with D1. It doesn't replace FedAvg + pers3 whatever it scores.

Not run on HAI: pers1, pers2 and pers5, 40 rounds, the stage split, `safe_ft` and transient bars.

Results are reported for test1 (H1) and test2 (H2-H4) as separate tables, plus a combined row, with the same columns as the SWaT tables. Every registry file also keeps each stream's threshold (`stream.<client>.factor`) and its 6 h block log (`stream.<client>.updates`: alarm rate, fine-tuned or not), so a slow rolling-median start can be told apart from a weak model.

## Clients

The split (`src/data_loaders/hai_clients.py`) never reads labels or attack times. Each training recording is one client with its own last 15% as validation. H1 is tested on test1, and test2 is cut by row count (`np.array_split`) into three equal pieces of 76,800 s for H2, H3 and H4 in time order. `tests/test_hai_clients.py` checks that the cuts stay the same when every label is flipped.

| Client | Train | Validation | Test | Test period |
| :--- | :--- | :--- | :--- | :--- |
| H1 | 66.30 h (seg 1, 4-8 Aug) | 11.70 h | test1, 15.0 h, 14 attacks | 12 Aug 16:00 - 13 Aug 07:00 |
| H2 | 68.85 h (seg 2, 13-16 Aug) | 12.15 h | test2 part 1, 21.33 h, 17 attacks | 17 Aug 00:00 - 21:20 |
| H3 | 29.75 h (seg 3, 19-21 Aug) | 5.25 h | test2 part 2, 21.33 h, 6 attacks | 17 Aug 21:20 - 18 Aug 18:40 |
| H4 | 46.75 h (seg 4, 22-25 Aug) | 8.25 h | test2 part 3, 21.33 h, 15 attacks | 18 Aug 18:40 - 19 Aug 16:00 |

Each client's train, validation and test data is one unbroken stretch of seconds, so the SWaT per-client functions run on it as they are. Only the centralized model, trained on all four recordings at once, uses `make_segment_windows`.

## Preprocessing on HAI

(a) Channels that are constant in the training data are dropped: 20 of the 86. That's stricter than SWaT, which only drops a channel if it is also constant in the attack file. With the SWaT rule, P2_Emerg and P2_OnOff would have been kept, and both never change in the normal data and change only on test2 attack rows (94 of 94 and 115 of 115 changed rows are attack rows). Keeping them would have let the test values choose two inputs that flag attacks by themselves.

(b) All four preprocessing steps are fitted on the pooled training data of the four clients: the constant-channel drop, the D1 channel pick (more than 5 distinct values), the min-max scaler and the difference-channel scale (`diff_scale`). So the preprocessing is centralized, and the report shouldn't say that nothing about a client's data leaves it. There's also no differential privacy or encryption in the federated runs.

## Pre-registered rolling-median lag

Each client's 24 h rolling median starts from its validation errors. If the test data starts on a shifted baseline, the median can only move once new seconds outnumber the validation seconds in its window, which takes min(validation length - 59 s, 12 h):

| Client | Validation | Median can move after |
| :--- | :--- | :--- |
| H1 | 11.70 h | 11.68 h (of 15 h of test1) |
| H2 | 12.15 h | 12.00 h |
| H3 | 5.25 h | 5.23 h |
| H4 | 8.25 h | 8.23 h |

The same thing showed up on SWaT on 10 Dec, where giving each client the full 19.7 h validation set instead of its own 3.94 h slice took centralized C2-C5 F1 from 0.740 to 0.517 (S2 channels, mean of seeds 0-2). On HAI the lag is a property of the data and applies equally to every compared method, since all of them use the same validation slice per client. The headline runs leave it as it is. Capping the median's starting history at 4 h is kept strictly as a post-hoc diagnostic, run only if a lockout actually shows up in the frozen results and reported in its own section, never in place of a headline number.

## Boundary check

This was done once after the split was fixed. It reads the labels, but the cuts don't depend on it.

- No client boundary falls inside an attack.
- The last attack before each boundary ends at least 59 min before it: 69 min before the end of test1 (train segment 2 starts 1 s later), 67 min before the end of test2 (train segment 3 starts 1 s later), 60 min before the H2/H3 cut and 61 min before the H3/H4 cut. So the 15 min late-alarm grace period never crosses into another client, and the first hour of segments 2 and 3 isn't post-attack recovery.
- In the other direction, an attack starts 305 s after the H3/H4 cut (the next one after the H2/H3 cut is 81 min later). H4's first 59 s have no score, so that attack is scored from H4's validation-based rolling median.

## Limits to state in the report

- Train segments 2-4 were recorded after test1, and segments 3-4 after test2. That's how HAI 23.05 ships its files, so H3 and H4 are trained on days after the ones they're tested on, and the pooled models see days after both test files. Every compared method has the same pairing.
- `notebooks/03_hai_eda.ipynb` looked at test labels (attack times, which channels move during attacks). Nothing frozen here was picked from that, but the report can only say the split and recipe are label-free, not that nobody looked at HAI labels.
- The four recordings come from one testbed, so they aren't four independent plants.
- test2 has 38 labelled attack runs, while `summary_label2.txt` lists 40. The report uses 38.
