# Centralized version 2: held-back check (18 Dec 2026)

Run once per seed, seeds 0-2, with the setup committed in d586b17 (`conv_ae_central_dev/NOTES.md`): D1m differences and a median floor c = 0.3, otherwise the original recipe. **Not a clean test:** SWaT C2-C5 and HAI test2 were both scored with other versions earlier in the project. They were not used to choose anything in version 2's tuning steps.

Version 1 = the original recipe. On SWaT it is the saved centralized D1 runs (seeds 0-2). On HAI it is the retrained centralized model from `conv_ae_diffc_hai_floor` (c = 0, all channels).

| data | version | F1 | Prec | Rec | FPR % | AUROC | AUPR | eTaPR F1 | attacks | +15 min | false ev/day |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SWaT C2-C5 | 1 | 0.827 | 0.857 | 0.799 | 2.14 | 0.945 | 0.855 | 0.495 | 20.0/23 | 22.0 | 20.9 |
| SWaT C2-C5 | **2** | 0.826 | 0.816 | 0.837 | 3.02 | 0.947 | 0.859 | 0.455 | **22.0/23** | 23.0 | 32.5 |
| HAI test2 | 1 | 0.239 | 0.314 | 0.193 | 1.60 | 0.666 | 0.214 | 0.121 | 8.3/38 | 11.0 | 16.9 |
| HAI test2 | **2** | **0.402** | 0.460 | 0.358 | 1.64 | 0.688 | 0.338 | 0.232 | **14.7/38** | 23.3 | 20.0 |

Per seed, version 2 (F1 / FPR % / attacks): SWaT 0.837 / 2.62 / 22, 0.822 / 3.20 / 22, 0.820 / 3.24 / 22. HAI 0.401 / 1.51 / 13, 0.367 / 2.16 / 14, 0.436 / 1.24 / 17.

HAI test2 per client (F1 / FPR % / attacks):

| version | H2 (17) | H3 (6) | H4 (15) |
|---|---|---|---|
| 1 | 0.037 / 1.27 / 1.7 | 0.003 / 1.97 / 1.0 | 0.449 / 1.53 / 5.7 |
| 2 | 0.162 / 1.78 / 6.3 | 0.242 / 0.82 / 1.0 | 0.581 / 2.34 / 7.3 |

## What this shows

- **The gain on HAI test1 carried over to test2, at a smaller size.** F1 and attacks caught go up on every seed, at about the same false-alarm rate.
- **SWaT keeps its F1** and catches 2 more attacks, but pays with more false alarms (FPR 2.1% -> 3.0%, false events 21 -> 33 per day) and a lower eTaPR F1.
- **HAI test2 is still weak.** About 23 of 38 attacks are missed, AUROC is 0.69, and 20 attacks are never caught on any seed. H3 catches 1 of 6.
- One 34-minute attack in H4 makes up 24% of test2's attack seconds and is almost fully covered, so it lifts the point F1.
- On SWaT, attack #27 (35,900 s in the labels) still dominates the point F1.

## Limits

3 seeds. Centralized only: version 2 has not been run with FedAvg or local-only. The HAI streams are per client (H2-H4), the SWaT stream is continuous through C1-C5.

Data: `runs_*.csv`, `attacks_*.csv` (seconds alarmed per attack). Script: `experiments/conv_ae_central_final.py`.
