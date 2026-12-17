# Federated results on HAI 23.05: the frozen SWaT recipe, run once

**These are test results.** Everything was fixed on SWaT and written down in `FREEZE.md` before any HAI run, and the code is the commit tagged `hai-freeze` (9d7a7b1). Nothing below was tuned on HAI, and each setting was run once per seed.

Every run uses the frozen model, `diffc_psb + SWA` (ConvAE, lag-10 difference channels from the name-free D1 rule), with the psb alarm rule and online fine-tuning every 6 h. On HAI the D1 rule gives 66 sensors plus 60 difference channels, 126 channels in total. Channels that are constant in the training data are dropped (20 of 86), which is stricter than SWaT; `FREEZE.md` explains why. The clients are the 4 HAI training recordings, H1-H4 (`split_hai_clients`, no labels used). H1 is tested on test1 (15 h, 14 attacks), and H2, H3 and H4 on three equal consecutive pieces of test2 (21.33 h each, 17, 6 and 15 attacks). As on SWaT, each client fits its own alarm threshold on its own validation slice and streams only its own test piece, starting from fresh weights and a fresh rolling-median history. The only thing that changes between the per-client settings is how the starting weights are trained.

| setting | script | how the starting weights are trained |
|---|---|---|
| Centralized (client-val) | `experiments/conv_ae_diffc_hai.py --centralized` | one model on the training windows of all 4 recordings (windows never cross a recording gap), 20 epochs, SWA over epochs 11-20 |
| Local-only | `experiments/conv_ae_diffc_hai.py` | each client trains its own model on its own training windows, 20 epochs, SWA over epochs 11-20 |
| FedAvg | `experiments/conv_ae_diffc_hai_flower.py` | Flower `run_simulation` (Ray), `FedAvg` strategy, 20 rounds x 1 local epoch, server-side SWA over rounds 11-20 |
| FedAvg + pers 3 | same, `--personalize-epochs 3` | FedAvg as above, then each client trains the SWA global model for 3 more epochs on its own normal training windows (the frozen FL recipe) |
| FedProx mu = 0.01 | same, `--strategy fedprox --mu 0.01` | FedAvg with a proximal term in local training; a secondary row, mu not tuned |
| Centralized (continuous) | `experiments/conv_ae_diffc_hai.py --continuous` | the client-val model of the same seed, with one alarm rule fitted on all 4 validation tails, streaming test1 and test2 whole (reference only) |

The Flower runs use 4 `ClientApp` nodes and one `ServerApp`, with `LoggedFedAvg` / `LoggedFedProx` from `experiments/conv_ae_diffc_flower_fedprox.py`, which stop the run if any client reply fails. All 9 Flower training runs finished, so no round ran without a client.

## Run

Centralized and local-only runs are on Windows (Python 3.14.7, flwr 1.43). The Flower runs need Ray, so they ran on the ThinkPad T480 (Linux, Python 3.12.3, flwr 1.45). Both machines use torch 2.15.0, `--threads 3` and `OMP_NUM_THREADS=3`, and the HAI files match: every registry file has the same client row counts and the same 20 dropped channels.

    python -m experiments.conv_ae_diffc_hai --centralized --seed 0                    # seeds 0, 1, 2
    python -m experiments.conv_ae_diffc_hai --seed 0
    python -m experiments.conv_ae_diffc_hai --continuous --seed 0 \
        --central-weights experiments/conv_ae_diffc_hai/outputs/<client-val run, same seed>/central_swa.pt
    python -m experiments.conv_ae_diffc_hai_flower --seed 0
    python -m experiments.conv_ae_diffc_hai_flower --seed 0 --personalize-epochs 3 \
        --global-weights experiments/conv_ae_diffc_hai_flower/outputs/<FedAvg run, same seed>/global_swa.pt
    python -m experiments.conv_ae_diffc_hai_flower --seed 0 --strategy fedprox --mu 0.01

One run took about 25 min for centralized (client-val), 19 min for local-only and 9-10 min for the continuous reference from saved weights (Windows laptop), and about 13 min for FedAvg or FedProx and 5 min for a personalisation run from saved weights (T480). All 18 runs have a registry file in `experiments/registry/`, every one on commit 9d7a7b1 with `uncommitted_changes: false`.

## Results, test1 and test2 together (52 attacks), mean ± std over seeds 0-2

| setting | F1 | Prec | Rec | FPR % | AUROC | AUPR | eTaPR F1 | attacks /52 | +15 min | false ev/day |
|---|---|---|---|---|---|---|---|---|---|---|
| Centralized (client-val) | 0.216 ± 0.003 | 0.321 | 0.162 | 1.43 ± 0.02 | 0.690 | 0.190 | 0.127 | 10.7 | 13.0 | 15.3 |
| Local-only | 0.231 ± 0.021 | 0.231 | 0.248 | 3.81 ± 1.69 | 0.641 | 0.191 | 0.116 | 13.0 | 16.3 | 15.1 |
| FedAvg | 0.278 ± 0.003 | 0.390 | 0.216 | 1.41 ± 0.02 | 0.686 | 0.228 | 0.137 | 11.3 | 15.3 | 14.3 |
| **FedAvg + pers 3 (frozen recipe)** | **0.271 ± 0.018** | 0.349 | 0.225 | **1.86 ± 0.76** | 0.666 | 0.218 | 0.132 | 11.7 | 14.7 | 15.2 |
| FedProx mu = 0.01 (secondary) | 0.265 ± 0.011 | 0.329 | 0.223 | 1.90 ± 0.12 | 0.670 | 0.222 | 0.135 | 14.3 | 24.0 | 24.2 |
| Centralized (continuous, reference) | 0.210 ± 0.003 | 0.345 | 0.151 | 1.20 ± 0.03 | 0.757 | 0.226 | 0.127 | 10.7 | 14.0 | 12.8 |

test1 (H1 only, 14 attacks):

| setting | F1 | Prec | Rec | FPR % | AUROC | AUPR | eTaPR F1 | attacks /14 | +15 min | false ev/day |
|---|---|---|---|---|---|---|---|---|---|---|
| Centralized (client-val) | 0.129 ± 0.011 | 0.522 | 0.074 | 0.40 ± 0.09 | 0.864 | 0.260 | 0.173 | 3.0 | 3.0 | 4.0 |
| Local-only | 0.134 ± 0.005 | 0.507 | 0.077 | 0.44 ± 0.08 | 0.837 | 0.253 | 0.174 | 3.0 | 3.0 | 4.5 |
| FedAvg | 0.120 ± 0.002 | 0.505 | 0.068 | 0.39 ± 0.06 | 0.789 | 0.231 | 0.170 | 3.0 | 3.0 | 4.0 |
| FedAvg + pers 3 | 0.135 ± 0.004 | 0.492 | 0.079 | 0.50 ± 0.18 | 0.817 | 0.248 | 0.174 | 3.0 | 3.0 | 5.1 |
| FedProx mu = 0.01 | 0.159 ± 0.017 | 0.213 | 0.130 | 2.97 ± 0.89 | 0.686 | 0.137 | 0.162 | 5.7 | 11.0 | 32.2 |
| Centralized (continuous) | 0.134 ± 0.008 | 0.454 | 0.079 | 0.56 ± 0.10 | 0.877 | 0.280 | 0.169 | 3.0 | 3.0 | 6.2 |

test2 (H2-H4, 38 attacks):

| setting | F1 | Prec | Rec | FPR % | AUROC | AUPR | eTaPR F1 | attacks /38 | +15 min | false ev/day |
|---|---|---|---|---|---|---|---|---|---|---|
| Centralized (client-val) | 0.237 ± 0.004 | 0.306 | 0.194 | 1.67 ± 0.04 | 0.653 | 0.205 | 0.115 | 7.7 | 10.0 | 17.9 |
| Local-only | 0.248 ± 0.027 | 0.221 | 0.308 | 4.59 ± 2.09 | 0.629 | 0.220 | 0.104 | 10.0 | 13.3 | 17.5 |
| FedAvg | 0.316 ± 0.003 | 0.382 | 0.269 | 1.64 ± 0.04 | 0.674 | 0.257 | 0.132 | 8.3 | 12.3 | 16.6 |
| FedAvg + pers 3 | 0.302 ± 0.026 | 0.341 | 0.278 | 2.18 ± 0.95 | 0.649 | 0.249 | 0.125 | 8.7 | 11.7 | 17.5 |
| FedProx mu = 0.01 | 0.302 ± 0.014 | 0.372 | 0.255 | 1.65 ± 0.29 | 0.660 | 0.249 | 0.118 | 8.7 | 13.0 | 22.3 |
| Centralized (continuous) | 0.231 ± 0.002 | 0.332 | 0.177 | 1.35 ± 0.02 | 0.714 | 0.222 | 0.114 | 7.7 | 11.0 | 14.3 |

Per seed, F1 / FPR % (test1 and test2 together):

| setting | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| Centralized (client-val) | 0.218 / 1.45 | 0.216 / 1.43 | 0.213 / 1.41 |
| Local-only | 0.239 / 4.82 | 0.207 / 4.75 | 0.247 / 1.86 |
| FedAvg | 0.281 / 1.40 | 0.278 / 1.39 | 0.276 / 1.44 |
| FedAvg + pers 3 | 0.281 / 1.48 | 0.281 / 1.38 | 0.251 / 2.74 |
| FedProx mu = 0.01 | 0.275 / 1.76 | 0.253 / 1.97 | 0.268 / 1.96 |
| Centralized (continuous) | 0.211 / 1.17 | 0.208 / 1.24 | 0.213 / 1.19 |

Per client, mean over seeds, F1 / FPR % / attacks caught:

| setting | H1 (14) | H2 (17) | H3 (6) | H4 (15) |
|---|---|---|---|---|
| Centralized (client-val) | 0.129 / 0.40 / 3.0 | 0.031 / 1.18 / 1.3 | 0.003 / 2.16 / 1.0 | 0.448 / 1.64 / 5.3 |
| Local-only | 0.134 / 0.44 / 3.0 | 0.049 / 1.24 / 2.3 | 0.022 / 5.95 / 1.7 | 0.454 / 6.54 / 6.0 |
| FedAvg | 0.120 / 0.39 / 3.0 | 0.055 / 1.50 / 2.3 | 0.001 / 1.75 / 1.0 | 0.565 / 1.68 / 5.0 |
| FedAvg + pers 3 | 0.135 / 0.50 / 3.0 | 0.052 / 1.34 / 2.3 | 0.002 / 1.81 / 1.0 | 0.514 / 3.41 / 5.3 |
| FedProx mu = 0.01 | 0.159 / 2.97 / 5.7 | 0.062 / 1.26 / 3.3 | 0.000 / 2.77 / 0.3 | 0.587 / 0.87 / 5.0 |

For a sense of scale, the PCA reference in `notebooks/03_hai_eda.ipynb` (95% of variance, threshold at the 99.9th percentile of training error, no time model) flags 10 of the 52 attacks, with 0.2% of normal test1 rows and 0.4% of normal test2 rows flagged. Its threshold and scoring differ from the psb rule, so it's a rough reference and not a row of the tables above.

## What this shows

- **Detection on HAI is weak for every setting.** The models catch 10.7 to 14.3 of the 52 attacks, with F1 between 0.21 and 0.28 and AUROC between 0.64 and 0.76, against AUROC around 0.92-0.94 on SWaT C2-C5. The ranking itself is weak (AUPR about 0.19-0.23), which suggests the ConvAE's reconstruction error doesn't separate most HAI attacks from normal seconds, and that moving the threshold alone wouldn't change much. That fits the EDA, where for 35 of the 52 attacks (6 in test1, 29 in test2) no single channel is outside its training range for more than 5% of the attack. On this data the recipe doesn't clearly beat the plain PCA reference.
- **Federated training again costs nothing against centralized training judged the same way.** FedAvg gets F1 0.278 ± 0.003 and centralized (client-val) gets 0.216 ± 0.003, with the gap on all three seeds and almost all of it on test2 (0.316 vs 0.237). The two have nearly the same AUROC (0.686 vs 0.690), so the gap seems to come from where the threshold lands on each client rather than from a better ranking. The runs were on different machines and Python versions, which could add a little to the gap, but that hasn't been tested.
- **Fitting each client to its own recording didn't help here.** This is the part of the SWaT result that didn't carry over. FedAvg + pers 3 gets 0.271 ± 0.018 against 0.278 for plain FedAvg, and local-only gets 0.231 with the highest false-alarm rate (3.81%). Personalisation lowered every client's validation loss (H2 from about 0.018 to 0.013, for example) without raising test F1. Local-only's false alarms come mostly from two 6 h blocks: H4 seed 0 (51.4% of seconds alarmed) and H3 seed 1 (44.5%).
- **The rolling-median lockout predicted in `FREEZE.md` didn't happen.** All 267 logged 6 h blocks (across every client and seed of every setting) fine-tuned, and test1 false-alarm rates stayed at 0.4-0.6% for every setting but FedProx, even though H1's median needed up to 11.7 h to move. Following `FREEZE.md`, the 4 h history-cap diagnostic was not run.
- **Most detections come from one client.** H4 (the last third of test2) has F1 0.45-0.59 in every setting. H2 and H3 together have 23 attacks, and no single run catches more than 4 of H2's 17 or more than 3 of H3's 6. test1 is weak too: every run of every setting except FedProx catches 3 of its 14 attacks.
- **FedProx trades false alarms for detections, mostly on test1.** It catches 14.3 attacks against 11.3 for FedAvg, but its test1 false-alarm rate goes from 0.39% to 2.97% and its test1 AUROC drops from 0.789 to 0.686. Its +15 min count is 24.0, so about 10 attacks are only reached by alarms in the 15 min after they end. It stays a secondary row, as `FREEZE.md` says.

## Limits

- **Train segments 2-4 were recorded after test1, and segments 3-4 after test2.** That's how HAI 23.05 ships its files, so H3 and H4 are trained on days after the days they're tested on, and the pooled models see days after both test files. Every setting has the same pairing.
- **The split and the recipe are label-free, but the HAI labels have been looked at.** `notebooks/03_hai_eda.ipynb` uses them (attack times, which channels move during attacks), and the boundary check in `FREEZE.md` read them once after the split was fixed. Nothing frozen was picked from them.
- **The preprocessing is centralized.** The constant-channel drop, the D1 channel pick, the min-max scaler and the difference scale are fitted on the pooled training data of all 4 clients. There's no differential privacy or encryption in the federated runs, so no formal privacy claim follows from these results.
- **Four recordings of one testbed are not four independent plants,** and H2-H4 are three pieces of one 64 h recording. Client differences come from the training recordings, not from separate sites.
- **3 seeds per setting, and the seeds only change training.** The test data is the same for every seed, so the ± values don't cover how much the numbers would move on other attacks.
- **test2 has 38 labelled attack runs,** while `summary_label2.txt` lists 40. These tables use the 38 in the label file.

## History

- 17 Dec: first version, all 18 runs (6 settings x seeds 0-2) on `hai-freeze` (9d7a7b1).
