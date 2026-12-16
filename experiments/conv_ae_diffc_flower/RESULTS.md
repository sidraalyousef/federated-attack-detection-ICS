# Federated results on SWaT: centralized, local-only, FedAvg and personalised FedAvg

**SWaT is the development set, so these are development results.** The clean test is HAI, run once with the recipe frozen. The recipe picked here for HAI is FedAvg (20 rounds x 1 local epoch, server-side SWA) followed by 3 personalisation epochs per client, with the name-free difference rule D1. How it was picked is under "Choosing the personalisation setting".

Every run uses the frozen model, `diffc_psb + SWA` (ConvAE with 43 sensors plus lag-10 difference channels), with the psb alarm rule and online fine-tuning every 6 h from `experiments/conv_ae_winners/RESULTS_final.md`. Two difference rules appear: S2 picks 12 channels by SWaT tag name (55 channels in total) and D1 picks 25 channels without using names (68 in total), which is the rule that will run on HAI. The data is split by time into 5 clients (`split_clients`); C1 is the development client, C2-C5 is the held-out part, and C4 has no attacks. In every setting below, each client fits its own alarm threshold on its own validation slice and then streams only its own part of the attack file, starting from fresh weights and a fresh rolling-median history. The only thing that changes between settings is how the starting weights are trained.

| setting | script | how the starting weights are trained |
|---|---|---|
| Centralized (client-val) | `experiments/conv_ae_diffc_local.py --centralized` | one model on all training windows, 20 epochs, SWA over epochs 11-20 (the same training as `conv_ae_winners`) |
| Local-only | `experiments/conv_ae_diffc_local.py` | each client trains its own model on its own training windows, 20 epochs, SWA over epochs 11-20 |
| FedAvg | `experiments/conv_ae_diffc_flower.py` | Flower `run_simulation` (Ray), `FedAvg` strategy, 20 rounds x 1 local epoch, server-side SWA over rounds 11-20 |
| FedAvg + pers N | same, `--personalize-epochs N` | FedAvg as above, then each client trains the SWA global model for N more epochs on its own normal training windows |

The FedAvg runs go through the real Flower simulation engine: 5 `ClientApp` nodes and one `ServerApp`, with 0 failed client replies in every round of every run. Nothing except model weights and window counts leaves a client. On dummy data the final weights match the in-process loop in `experiments/conv_ae_diffc_fedavg.py` to within 2e-7.

## Run

Centralized and local-only runs are on Windows. The Flower runs need Ray, which doesn't install on Python 3.14 for Windows, so they ran on Linux (ThinkPad T480, 16 GB RAM, `pip install "flwr[simulation]"`).

    python -m experiments.conv_ae_diffc_local --centralized --seed 0                  # seeds 0, 1, 2
    python -m experiments.conv_ae_diffc_local --seed 0
    python -m experiments.conv_ae_diffc_flower --seed 0
    python -m experiments.conv_ae_diffc_flower --seed 0 --personalize-epochs 3 \
        --global-weights experiments/conv_ae_diffc_flower/outputs/<FedAvg run, same seed>/global_swa.pt

Add `--diff-rule D1` for the D1 rows. `--global-weights` reuses the 20-round FedAvg model of the same seed, so the personalisation rows differ from the FedAvg row only in the personalisation step. One run takes roughly 7-10 min for centralized or local-only (Windows laptop), 7 min for FedAvg and 3 min for a personalisation run from saved weights (T480). Every run has a registry file in `experiments/registry/`, all made on committed code (`uncommitted_changes: false`).

## Results, C2-C5 (held-out part), mean ± std over seeds 0-2

S2 channels (55):

| setting | F1 | Prec | Rec | FPR % | AUROC | AUPR | eTaPR F1 | attacks /23 | +15 min | false ev/day | C1 F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Centralized (client-val) | 0.740 ± 0.062 | 0.686 | 0.813 | 6.35 ± 3.59 | 0.939 | 0.867 | 0.505 | 19.3 | 21.3 | 10.6 | 0.510 |
| Local-only | 0.810 ± 0.038 | 0.844 | 0.782 | 2.42 ± 1.60 | 0.930 | 0.842 | 0.517 | 19.0 | 22.0 | 11.5 | 0.426 |
| FedAvg | 0.739 ± 0.054 | 0.708 | 0.778 | 5.37 ± 2.70 | 0.919 | 0.833 | 0.486 | 18.3 | 21.3 | 9.4 | 0.473 |
| FedAvg + pers 1 | 0.843 ± 0.009 | 0.916 | 0.781 | 1.16 ± 0.40 | 0.929 | 0.846 | 0.526 | 18.7 | 21.3 | 11.3 | 0.475 |
| FedAvg + pers 2 | 0.843 ± 0.006 | 0.909 | 0.786 | 1.26 ± 0.16 | 0.930 | 0.847 | 0.528 | 20.0 | 22.3 | 13.4 | 0.454 |
| FedAvg + pers 3 | 0.822 ± 0.052 | 0.855 | 0.795 | 2.33 ± 2.10 | 0.930 | 0.848 | 0.562 | 20.0 | 22.3 | 11.3 | 0.489 |

D1 channels (68, the HAI rule):

| setting | F1 | Prec | Rec | FPR % | AUROC | AUPR | eTaPR F1 | attacks /23 | +15 min | false ev/day | C1 F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Centralized (client-val) | 0.709 ± 0.030 | 0.634 | 0.807 | 7.53 ± 1.52 | 0.936 | 0.844 | 0.412 | 19.7 | 22.0 | 19.2 | 0.500 |
| Local-only | 0.768 ± 0.046 | 0.748 | 0.792 | 4.41 ± 1.94 | 0.929 | 0.819 | 0.423 | 20.0 | 22.7 | 26.4 | 0.454 |
| FedAvg | 0.684 ± 0.047 | 0.608 | 0.787 | 8.32 ± 2.80 | 0.919 | 0.805 | 0.391 | 19.7 | 22.7 | 23.5 | 0.456 |
| **FedAvg + pers 3 (frozen for HAI)** | **0.792 ± 0.036** | 0.795 | 0.791 | **3.34 ± 1.48** | 0.925 | 0.802 | 0.432 | 20.3 | 22.7 | 26.8 | 0.482 |

Per seed, C2-C5 F1 / FPR %:

| setting | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| S2 centralized (client-val) | 0.757 / 4.92 | 0.791 / 3.71 | 0.671 / 10.44 |
| S2 local-only | 0.822 / 1.94 | 0.841 / 1.11 | 0.768 / 4.20 |
| S2 FedAvg | 0.676 / 8.49 | 0.769 / 3.66 | 0.771 / 3.97 |
| S2 FedAvg + pers 3 | 0.764 / 4.73 | 0.839 / 1.47 | 0.862 / 0.80 |
| D1 centralized (client-val) | 0.744 / 5.84 | 0.689 / 8.79 | 0.695 / 7.94 |
| D1 local-only | 0.819 / 2.23 | 0.732 / 5.93 | 0.752 / 5.06 |
| D1 FedAvg | 0.715 / 6.41 | 0.630 / 11.54 | 0.708 / 7.00 |
| D1 FedAvg + pers 3 | 0.811 / 2.56 | 0.814 / 2.41 | 0.750 / 5.04 |

For reference, `RESULTS_final.md` streams one centralized model through C1-C5 without stopping, so its fine-tuned weights and rolling median carry over from one day into the next. That gives C2-C5 F1 0.852 ± 0.008 / FPR 1.10% with S2 and 0.829 ± 0.010 / 2.08% with D1 (5 seeds). It's the best case for a single plant-wide monitor, not a like-for-like row for the tables above, since no client in the federated setup ever sees another client's days.

A few FedAvg variants were run with seed 0 only (S2, C2-C5 F1 / FPR %): 40 rounds gave 0.587 / 15.05, 5 personalisation epochs gave 0.728 / 6.53, and FedProx with mu = 0.01 (Sid's in-process script, run on uncommitted code) gave 0.656 / 9.56.

## Choosing the personalisation setting

Personalisation was first tried with 2 epochs, and that choice was made after the C2-C5 numbers for plain FedAvg had been seen. To get a cleaner choice, a rule was fixed before running anything else: take the number of epochs with the highest mean C1 F1 over seeds 0-2. Epochs 1 and 3 were then run from the same saved FedAvg models. Mean C1 F1 came out at 0.473 (0 epochs), 0.475 (1), 0.454 (2) and 0.489 (3), so the rule picks 3 epochs. The spread between 1, 2 and 3 epochs on C1 is only about 0.035, and re-running pers 2 for seed 0 from the saved weights on a different CPU thread count moved its C1 F1 by about 0.01, so C1 can't really tell these three apart. What C1 and C2-C5 both agree on is that some personalisation beats none. Pers 3 is kept as the HAI setting because the rule says so, and the D1 runs were done with it after the choice was made.

## What this shows

- **Federated training costs about nothing against centralized training when both are judged the same way.** With S2, FedAvg gets F1 0.739 and centralized (client-val) gets 0.740; with D1 it's 0.684 against 0.709, inside one seed's standard deviation. Centralized has the better threshold-free ranking (AUPR 0.867 vs 0.833 with S2), which fits with it taking about 5 times more optimiser steps (20 passes over all the data against 20 rounds of 1 local epoch per client).
- **Fitting each client to its own days is what helps.** Local-only and personalised FedAvg both beat the two single global models on both rules. With D1, FedAvg + pers 3 cuts false alarms from 8.32% to 3.34% and raises F1 from 0.684 to 0.792 over plain FedAvg. It also has the best F1 of the four D1 settings, though its lead over local-only (0.792 vs 0.768) is smaller than the seed-to-seed spread, and local-only has the slightly higher AUPR (0.819 vs 0.802).
- **Most false alarms sit in the first 6 h of C3, before the first online fine-tune.** Plain FedAvg and centralized (client-val) spike there on every seed, with C3's false-alarm rate between 8.9% and 21.5% across both rules (the first 6 h block alone reaches 21-62% of seconds alarmed in the logged runs). Personalised FedAvg avoids the spike on 2 of 3 D1 seeds and local-only on 1 of 3. This lines up with the analyser drift found on 24 Nov (AIT201, AIT203, AIT402, AIT501, AIT502, AIT504 leaving the training range on the attack days), but that link is a hypothesis: no per-sensor check has been run on these blocks.
- **D1 is a bit worse than S2 everywhere.** F1 drops by 0.03 to 0.06 and false events per day roughly double (from about 9-13 to 19-27). The continuous centralized model shows the same drop (0.852 to 0.829), so the cost comes from the channel rule and not from federation.
- **Longer training hurt.** 40 FedAvg rounds and 5 personalisation epochs both had lower validation loss and much higher false-alarm rates (15.05% and 6.53%). A model that fits the normal file more tightly seems to react more strongly to the drift in the attack file. Personalisation uses the pretraining learning rate (1e-3, ten times the online fine-tuning rate), which may add to this; it hasn't been tested.

## Stage split `stage-5-S5+6` (local-only, seed 0)

These are the `stage-5-S5+6` runs (same name in the registry; their run IDs and output folders still say `stage-5`), with stage 6 grouped with stage 5. With the plant split into 5 stage clients (S1, S2, S3, S4, S5+6) and an alarm whenever any stage is above its own threshold, local-only gets C2-C5 F1 0.527, FPR 24.98%, 22/23 attacks and 92.3 false events per day with the usual p99 threshold. Since 5 independent stages at p99 would already give about 4.9% false alarms on normal data, `--sidak` moves each stage to the 99.8th percentile, which brings the plant back to about 1% if the stages were independent. That gives F1 0.565, FPR 20.46% and 70.5 false events per day, still with 22/23 attacks. The ranking is good (AUROC 0.941, AUPR 0.880, close to the continuous centralized model), so the false alarms come from the threshold step and not from weak stage models. Over the whole file, most of them come from S2 (8.98% alone) and S4 (5.43%). S2's alarms jump after hour 30 of the attack file, when pump P201 (excluded from the inputs) starts running and the S2 sensors move to levels never seen in training; one 6 h block there has 99.4% alarms and too few normal-looking windows to fine-tune on. The federated `stage-5-S5+6` runs are in Sid's `experiments/conv_ae_diffc_flower_fedprox.py`.

## Limits

- **SWaT C2-C5 has been looked at many times** (pers 2, 40 rounds, pers 5, FedProx), so it's a development set. Only HAI with the frozen recipe counts as a test.
- **Client validation data doesn't come from the same days as client training data.** `split_clients` gives client k piece k of the training part and piece k of a separate validation part (the last 15% of the normal file). Personalising therefore raises C1's validation loss from about 0.036-0.041 to 0.064-0.095, while C4's and C5's go down. This also makes C1 a noisy place to choose settings.
- **3 seeds per setting,** and 1 seed for the 40-round, pers 5, FedProx and `stage-5-S5+6` rows. The older S2 runs (local-only, FedAvg, pers 1-3) didn't pin CPU threads; the D1 and centralized (client-val) runs use `--threads 3`. Re-running one run on a different thread count moved C1 F1 by about 0.01 and C2-C5 F1 by 0.001.
- **The time split is a stand-in for separate sites.** Five consecutive days of one plant give clients with drifting data, not five independent plants.
- **Each setting misses about 3-5 of the 23 test attacks,** and C1 stays weak for every model (F1 between about 0.43 and 0.51).
- **The min-max scaler is fit on all training data at once.** In a real deployment it would come from one round of per-client min/max aggregation, which gives the same numbers without sharing raw rows.

## History

- 9 Dec: first version (local-only, FedAvg, FedAvg + pers 2 with S2).
- 10 Dec: added centralized (client-val), pers 1 and pers 3, all D1 rows and the stage split (`stage-5-S5+6`). The centralized comparison now uses the same per-client streaming as FedAvg. Runs named "Centralized cold-start" in the registry gave each client the full 19.7 h validation set as rolling-median history, which delays the median by about 12 h; they aren't used here.
