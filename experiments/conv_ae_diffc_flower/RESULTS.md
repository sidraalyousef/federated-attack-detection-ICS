# Federated results on SWaT: local-only, FedAvg and personalised FedAvg

**SWaT is the development set, so these are development results.** The personalisation setting was picked after the C2-C5 numbers had been seen (details under "Limits"). The clean test is HAI with the recipe frozen.

All runs use the frozen model, `diffc_psb + SWA` (ConvAE, 43 sensors + 12 lag-10 difference channels = 55 channels, rule S2), with the same psb alarm rule and online fine-tuning every 6 h as in `experiments/conv_ae_winners/RESULTS_final.md`. The data is split by time into 5 clients (`split_clients`, C4 has no attacks). Each client fits its own alarm threshold on its own validation data and then streams only its own part of the attack file. Nothing except model weights and window counts leaves a client.

| setting | script | training |
|---|---|---|
| Local-only | `experiments/conv_ae_diffc_local.py` | each client trains its own model for 20 epochs, SWA over epochs 11-20 |
| FedAvg | `experiments/conv_ae_diffc_flower.py` | Flower `run_simulation` (Ray), `FedAvg` strategy, 20 rounds x 1 local epoch, server-side SWA over rounds 11-20 |
| FedAvg + pers 2 | same, `--personalize-epochs 2` | FedAvg as above, then each client trains the SWA global model for 2 more epochs on its own normal training windows before streaming |

The FedAvg runs go through the real Flower simulation engine: 5 `ClientApp` nodes and one `ServerApp`, with 0 failed client replies in every round of every run. On dummy data, the final weights match the in-process loop in `experiments/conv_ae_diffc_fedavg.py` to within 2e-7.

## Run

Local-only runs on Windows. The Flower runs need Ray, which doesn't install on Python 3.14 for Windows, so they ran on Linux (ThinkPad T480, 16 GB RAM, `pip install "flwr[simulation]"`).

    python -m experiments.conv_ae_diffc_local --seed 0              # also --seed 1, --seed 2
    python -m experiments.conv_ae_diffc_flower --seed 0             # also --seed 1, --seed 2
    python -m experiments.conv_ae_diffc_flower --seed 0 --personalize-epochs 2   # also seeds 1, 2

Runtime per run is about 9 min for local-only (Windows laptop) and 6-7 min for FedAvg (T480), or 10 min with 40 rounds. Every run has a registry file in `experiments/registry/`, and all of them were made on committed code (`uncommitted_changes: false`).

## Results, C2-C5 (held-out part), mean ± std over seeds 0-2

| setting | F1 | Prec | Rec | FPR % | AUROC | AUPR | eTaPR F1 | attacks /23 | +15 min | false ev/day |
|---|---|---|---|---|---|---|---|---|---|---|
| Centralized, from RESULTS_final.md (5 seeds) | 0.852 ± 0.008 | 0.920 | 0.794 | 1.10 | 0.946 | 0.882 | 0.584 | 20.0 | 22.0 | 9.1 |
| Local-only | 0.810 ± 0.038 | 0.844 | 0.782 | 2.42 ± 1.57 | 0.930 | 0.842 | 0.517 | 19.0 | 22.0 | 11.5 |
| FedAvg | 0.739 ± 0.054 | 0.708 | 0.778 | 5.37 ± 2.70 | 0.919 | 0.833 | 0.486 | 18.3 | 21.3 | 9.4 |
| **FedAvg + pers 2** | **0.843 ± 0.006** | **0.909** | 0.786 | **1.27 ± 0.16** | 0.930 | 0.847 | 0.528 | 20.0 | 22.3 | 13.4 |

Per seed, C2-C5 F1 / FPR %:

| setting | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| Local-only | 0.822 / 1.94 | 0.841 / 1.11 | 0.768 / 4.20 |
| FedAvg | 0.676 / 8.49 | 0.769 / 3.66 | 0.771 / 3.97 |
| FedAvg + pers 2 | 0.844 / 1.23 | 0.837 / 1.44 | 0.847 / 1.13 |

On C1 (the development client, 12 attacks) the F1 / FPR % values are: local-only 0.426 / 0.87, FedAvg 0.473 / 0.77, FedAvg + pers 2 0.454 / 1.26. Centralized gets 0.494 / 1.70 there.

Two other FedAvg settings were tried with seed 0 only (C2-C5 F1 / FPR %): 40 rounds gave 0.587 / 15.05 and 5 personalisation epochs gave 0.728 / 6.53. Both are worse than 20 rounds with 2 personalisation epochs.

## What this shows

- **Personalised FedAvg comes within 0.01 F1 of the centralized model** (0.843 vs 0.852) and has about the same false-alarm rate (1.27% vs 1.10%), even though no raw sensor data is pooled. It's also the steadiest setting here: F1 moves by only 0.01 across the three seeds. Plain FedAvg moves by about 0.10, and local-only by about 0.07.
- **Almost all of plain FedAvg's loss comes from the first 6 h of the later clients,** before the first online fine-tuning update. In seed 0 the first block of C3 has 47.6% of seconds alarmed and C5 has 49.6%, then both fall to around 1-2% once the model has been fine-tuned. With 2 personalisation epochs, C3's first block stays at 1.3-2.1% on all three seeds.
- **The first-block problem isn't specific to FedAvg.** Local-only seed 2 also gets 44.3% alarms in C3's first block. It looks like the analyser drift found on 24 Nov (AIT201, AIT203, AIT402, AIT501, AIT502, AIT504 leaving the training range on the attack days) hitting whichever model doesn't happen to fit the later days well. That's a hypothesis: no per-sensor check has been run on these blocks yet.
- **More federated training made it worse, not better.** 40 rounds gives the lowest validation loss (0.0158 vs 0.0263 at round 20) but 65% alarms in the first blocks of C3, C4 and C5, and an FPR of 15%. A model that fits the normal file more tightly seems to react more strongly to the drift in the attack file.
- **Personalised FedAvg has more separate false events per day** (13.4 vs 9.4 for FedAvg) even though it has far fewer false-alarm seconds. Its false alarms are short and spread out, while plain FedAvg's come in long blocks.

## Limits

- **The setting was chosen after looking at the test part.** On C1, the development client, plain FedAvg has a slightly higher F1 than personalised FedAvg (0.473 vs 0.454), so the usual rule of choosing on C1 would have kept plain FedAvg. Personalisation was tried because C3-C5 had failed. There is a reason for it that doesn't depend on test labels (non-IID clients are the usual case for personalised FL), but the C2-C5 numbers for it shouldn't be read as an untouched test.
- **Client validation data doesn't come from the same days as client training data.** `split_clients` gives client k piece k of the training part and piece k of a separate validation part (the last 15% of the normal file). Personalising therefore raises C1's validation loss from 0.040 to 0.080 and C2's from 0.032 to 0.062, while C4's and C5's go down. The per-client validation loss isn't a clean signal for the early clients.
- **There are 3 seeds per setting,** against 5 for the centralized row. The 40-round and 5-epoch settings have one seed each.
- **The centralized row isn't a like-for-like comparison.** That run streams one model through C1-C5 in order, while the federated and local-only runs stream each client on its own (see the docstring of `experiments/conv_ae_diffc_fedavg.py`).
- **Each setting misses about 3-5 of the 23 test attacks,** and C1 stays weak for every model, with F1 between about 0.43 and 0.49.
