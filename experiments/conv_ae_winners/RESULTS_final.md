# ConvAE final results on SWaT: 5 seeds, final code

**SWaT is the development set: these are development results. The clean test is HAI with the frozen recipe.**

Measurement run only: no setting was changed and nothing was chosen from these numbers. Three
models, seeds 0-4, plain online fine-tuning (no transient bars, no safe FT), all streamed with
one code version and one thread setting (3 threads).

| name in tables | command | what it is |
|---|---|---|
| psb_online | `--models psb` | main low-false-alarm model, 43 sensors |
| diffc_psb + SWA (S2) | `--models diffc` | main high-recall model, 43 sensors + 12 differences (SWaT tag names) |
| diffc_psb + SWA (D1) | `--models diffc --diff-rule D1` | the same model with the name-free rule that will run on HAI: 43 + 25 differences |

Splits: C1 is the development client (settings were chosen on it), C2-C5 is the held-out part
(headline), C1-C5 is the whole attack file. "attacks" = attacks with an alarm inside them,
"+15 min" = also counting alarms up to 15 min after the attack ends, delays in seconds from the
attack start to its first alarm (median over caught attacks). FPR in %.

## Run

    set OMP_NUM_THREADS=3
    python -m experiments.conv_ae_winners --models psb diffc --seeds 0 1 2 3 4 --threads 3 \
        --out experiments/conv_ae_winners/outputs/final
    python -m experiments.conv_ae_winners --models diffc --diff-rule D1 --seeds 0 1 2 3 4 --threads 3 \
        --out experiments/conv_ae_winners/outputs/final
    python -m experiments.conv_ae_final_report --out experiments/conv_ae_winners/outputs/final

(Each `conv_ae_winners` pass writes `runs.csv`; rename them to `runs_S2.csv` / `runs_D1.csv`
before the report, which merges them. See the report script's docstring.)

**Weights.** Seeds 0-2 of all three models are the cached weights of the generic run
(`outputs/generic/weights/`), copied into `outputs/final/weights/`. Seeds 3-4 of all three were
trained new in this run with 3 threads (the generic folder also has psb / diffc seeds 3-4 from an
older run; they were not used, so every new weight file has the same thread setting).
`--weights-dir` was therefore not passed; the weights come from the run's own cache folder.

**Reproducibility.** `--threads` now defaults to 3 and the script warns if `OMP_NUM_THREADS`
differs; both values are written to `runs.csv`. Check before the full run: psb seed 0 is
identical to the generic run's psb seed 0 up to the first fine-tuning update (6 h into C1; the
first different second is the first window after that update), and bit-identical over the whole
stream to the plain-FT run in `outputs/safe_ft/` (also 3 threads). The five seeds were run as
parallel processes (different seeds, 3 threads each), which does not change the numbers.

Outputs (gitignored), `experiments/conv_ae_winners/outputs/final/`: `runs.csv` (every metric per
model x seed x split), `summary.csv` (mean / std), `attacks.csv` (per attack x model x seed),
`tables.md` (the tables below), `updates_*.csv` (fine-tuning logs), `scores/`, `weights/`, `logs/`.

## Results by split

### C1 (dev): mean ± std over 5 seeds (12 attacks)

| model | F1 | Prec | Rec | FPR % | PA F1 | PA%K-AUC | eTaPR F1 | AUROC | AUPR | attacks | +15 min | false ev/day | median delay s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| psb_online | 0.506 ± 0.032 | 0.650 ± 0.116 | 0.433 ± 0.096 | 1.80 ± 1.24 | 0.556 ± 0.081 | 0.516 ± 0.039 | 0.361 ± 0.041 | 0.825 ± 0.016 | 0.537 ± 0.041 | 5.4 ± 1.9 | 7.0 ± 1.4 | 19.2 ± 6.8 | 2 ± 4 |
| diffc_psb + SWA (S2) | 0.494 ± 0.032 | 0.619 ± 0.035 | 0.411 ± 0.032 | 1.70 ± 0.18 | 0.637 ± 0.053 | 0.511 ± 0.045 | 0.369 ± 0.038 | 0.811 ± 0.008 | 0.515 ± 0.020 | 7.2 ± 0.4 | 9.0 ± 0.0 | 21.8 ± 0.0 | 0 ± 0 |
| diffc_psb + SWA (D1) | 0.493 ± 0.043 | 0.558 ± 0.041 | 0.444 ± 0.057 | 2.37 ± 0.36 | 0.689 ± 0.018 | 0.509 ± 0.044 | 0.343 ± 0.032 | 0.818 ± 0.016 | 0.515 ± 0.021 | 8.0 ± 0.0 | 9.0 ± 0.0 | 25.8 ± 2.5 | 0 ± 0 |

Worst seed (seed in brackets):

| model | lowest F1 | highest FPR % | most false ev/day |
|---|---|---|---|
| psb_online | 0.478 (1) | 3.69 (3) | 29.39 (3) |
| diffc_psb + SWA (S2) | 0.471 (1) | 1.93 (1) | 21.81 (0) |
| diffc_psb + SWA (D1) | 0.451 (3) | 2.68 (3) | 28.44 (0) |

### C2-C5 (test): mean ± std over 5 seeds (23 attacks)

| model | F1 | Prec | Rec | FPR % | PA F1 | PA%K-AUC | eTaPR F1 | AUROC | AUPR | attacks | +15 min | false ev/day | median delay s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| psb_online | 0.866 ± 0.004 | 0.937 ± 0.027 | 0.805 ± 0.015 | 0.88 ± 0.41 | 0.928 ± 0.008 | 0.913 ± 0.004 | 0.603 ± 0.026 | 0.939 ± 0.003 | 0.878 ± 0.008 | 15.2 ± 1.6 | 17.0 ± 1.2 | 6.1 ± 3.0 | 11 ± 9 |
| diffc_psb + SWA (S2) | 0.852 ± 0.008 | 0.920 ± 0.014 | 0.794 ± 0.006 | 1.10 ± 0.22 | 0.943 ± 0.006 | 0.901 ± 0.008 | 0.584 ± 0.037 | 0.946 ± 0.002 | 0.882 ± 0.009 | 20.0 ± 0.0 | 22.0 ± 0.0 | 9.1 ± 2.2 | 0 ± 0 |
| diffc_psb + SWA (D1) | 0.829 ± 0.010 | 0.860 ± 0.023 | 0.800 ± 0.002 | 2.08 ± 0.41 | 0.915 ± 0.011 | 0.877 ± 0.011 | 0.503 ± 0.037 | 0.945 ± 0.002 | 0.857 ± 0.006 | 20.0 ± 0.0 | 22.0 ± 0.0 | 19.6 ± 5.7 | 0 ± 0 |

Worst seed (seed in brackets):

| model | lowest F1 | highest FPR % | most false ev/day |
|---|---|---|---|
| psb_online | 0.859 (3) | 1.44 (3) | 10.24 (3) |
| diffc_psb + SWA (S2) | 0.839 (0) | 1.48 (0) | 12.80 (0) |
| diffc_psb + SWA (D1) | 0.812 (1) | 2.75 (1) | 28.15 (1) |

### C1-C5 (whole file): mean ± std over 5 seeds (35 attacks)

| model | F1 | Prec | Rec | FPR % | PA F1 | PA%K-AUC | eTaPR F1 | AUROC | AUPR | attacks | +15 min | false ev/day | median delay s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| psb_online | 0.829 ± 0.005 | 0.909 ± 0.043 | 0.764 ± 0.022 | 1.10 ± 0.60 | 0.891 ± 0.006 | 0.874 ± 0.003 | 0.528 ± 0.029 | 0.926 ± 0.005 | 0.848 ± 0.010 | 20.6 ± 3.4 | 24.0 ± 2.5 | 9.1 ± 3.6 | 2 ± 4 |
| diffc_psb + SWA (S2) | 0.816 ± 0.009 | 0.893 ± 0.015 | 0.751 ± 0.008 | 1.24 ± 0.19 | 0.911 ± 0.009 | 0.862 ± 0.010 | 0.519 ± 0.033 | 0.931 ± 0.002 | 0.848 ± 0.008 | 27.2 ± 0.4 | 31.0 ± 0.0 | 12.0 ± 1.7 | 0 ± 0 |
| diffc_psb + SWA (D1) | 0.793 ± 0.008 | 0.831 ± 0.023 | 0.760 ± 0.008 | 2.15 ± 0.38 | 0.890 ± 0.012 | 0.839 ± 0.008 | 0.456 ± 0.022 | 0.931 ± 0.002 | 0.824 ± 0.005 | 28.0 ± 0.0 | 31.0 ± 0.0 | 21.0 ± 4.4 | 0 ± 0 |

Worst seed (seed in brackets):

| model | lowest F1 | highest FPR % | most false ev/day |
|---|---|---|---|
| psb_online | 0.822 (3) | 1.96 (3) | 14.66 (3) |
| diffc_psb + SWA (S2) | 0.803 (0) | 1.57 (0) | 14.87 (0) |
| diffc_psb + SWA (D1) | 0.784 (1) | 2.72 (1) | 27.12 (1) |


**Reading the tables.** On C2-C5, psb_online has the best F1 and the fewest false alarms;
diffc S2 catches about 5 more attacks (20 vs 15 of 23) for about 3 more false events/day and
is much steadier across seeds (it catches the same attacks with every seed; psb's attack count
varies from 14 to 18). diffc D1 catches the same attacks as S2 on C2-C5, but has about twice
the false alarms (FPR 2.1% vs 1.1%, 19.6 vs 9.1 false events/day) and F1 0.023 lower: this is
the price of the name-free rule on SWaT, already seen in `RESULTS_generic.md`. psb seed 3 is
the outlier of psb (more attacks, more false alarms; on C1 it has 29 false events/day).

## Per attack: seeds that catch it (alarm inside the attack)

| # | client | start (s into attack file) | length (s) | psb_online (/5) | diffc_psb + SWA (S2) (/5) | diffc_psb + SWA (D1) (/5) |
|---|---|---|---|---|---|---|
| 1 | C1 | 1754 | 940 | 2 | 1 | 5 |
| 2 | C1 | 3068 | 443 | 5 | 5 | 5 |
| 3 | C1 | 4920 | 383 | 2 | 5 | 5 |
| 4 | C1 | 6459 | 390 | 0 | 0 | 0 |
| 5 | C1 | 7255 | 196 | 5 | 5 | 5 |
| 6 | C1 | 7705 | 429 | 2 | 5 | 5 |
| 7 | C1 | 11410 | 964 | 5 | 5 | 5 |
| 8 | C1 | 15380 | 721 | 5 | 5 | 5 |
| 9 | C1 | 73800 | 721 | 0 | 0 | 0 |
| 10 | C1 | 90685 | 233 | 0 | 0 | 0 |
| 11 | C1 | 92140 | 431 | 0 | 0 | 0 |
| 12 | C1 | 93445 | 276 | 1 | 5 | 5 |
| 13 | C2 | 103092 | 717 | 5 | 5 | 5 |
| 14 | C2 | 115843 | 259 | 5 | 5 | 5 |
| 15 | C2 | 116143 | 395 | 5 | 5 | 5 |
| 16 | C2 | 117000 | 721 | 1 | 5 | 5 |
| 17 | C2 | 132918 | 463 | 5 | 5 | 5 |
| 18 | C2 | 142954 | 697 | 5 | 5 | 5 |
| 19 | C2 | 172268 | 321 | 5 | 5 | 5 |
| 20 | C2 | 172910 | 612 | 0 | 5 | 5 |
| 21 | C2 | 198296 | 1445 | 5 | 5 | 5 |
| 22 | C3 | 227828 | 35900 | 5 | 5 | 5 |
| 23 | C3 | 279120 | 121 | 0 | 0 | 0 |
| 24 | C3 | 280060 | 1171 | 5 | 5 | 5 |
| 25 | C3 | 302653 | 367 | 0 | 5 | 5 |
| 26 | C5 | 347679 | 601 | 0 | 5 | 5 |
| 27 | C5 | 361191 | 444 | 0 | 5 | 5 |
| 28 | C5 | 371479 | 101 | 5 | 5 | 5 |
| 29 | C5 | 371855 | 481 | 1 | 0 | 0 |
| 30 | C5 | 389680 | 540 | 1 | 5 | 5 |
| 31 | C5 | 436541 | 469 | 5 | 5 | 5 |
| 32 | C5 | 437417 | 281 | 5 | 5 | 5 |
| 33 | C5 | 438147 | 401 | 5 | 5 | 5 |
| 34 | C5 | 438621 | 297 | 5 | 5 | 5 |
| 35 | C5 | 443501 | 1690 | 3 | 0 | 0 |

- psb_online: caught by all 5 seeds 18, by some 8, by none 9
- diffc_psb + SWA (S2): caught by all 5 seeds 27, by some 1, by none 7
- diffc_psb + SWA (D1): caught by all 5 seeds 28, by some 0, by none 7

Attacks are numbered in time order over the whole attack file (start = second within the file). Attacks 4, 9, 10, 11 and 23 are missed by every model and seed.

## Comparison with earlier runs (C2-C5)


| model | run | seeds | F1 | FPR % | attacks /23 | false ev/day |
|---|---|---|---|---|---|---|
| psb_online | **final (this run)** | 0,1,2,3,4 | 0.866 | 0.88 | 15.2 | 6.1 |
| psb_online | final, seeds 0-2 only | 0,1,2 | 0.866 | 0.77 | 14.3 | 5.5 |
| psb_online | generic (default threads) | 0,1,2 | 0.869 | 0.75 | 14.7 | 5.5 |
| psb_online | safe_ft plain FT (3 threads) | 0,1,2 | 0.866 | 0.77 | 14.3 | 5.5 |
| diffc_psb + SWA (S2) | **final (this run)** | 0,1,2,3,4 | 0.852 | 1.10 | 20.0 | 9.1 |
| diffc_psb + SWA (S2) | final, seeds 0-2 only | 0,1,2 | 0.851 | 1.15 | 20.0 | 9.3 |
| diffc_psb + SWA (S2) | generic (default threads) | 0,1,2 | 0.851 | 1.15 | 20.0 | 9.3 |
| diffc_psb + SWA (S2) | safe_ft plain FT (3 threads) | 0,1,2 | 0.851 | 1.15 | 20.0 | 9.3 |
| diffc_psb + SWA (D1) | **final (this run)** | 0,1,2,3,4 | 0.829 | 2.08 | 20.0 | 19.6 |
| diffc_psb + SWA (D1) | final, seeds 0-2 only | 0,1,2 | 0.827 | 2.14 | 20.0 | 20.9 |
| diffc_psb + SWA (D1) | generic (default threads) | 0,1,2 | 0.827 | 2.14 | 20.0 | 21.0 |

- **Generic run** (`RESULTS_generic.md`, 3 seeds, torch's default thread count): the same weights
  as seeds 0-2 here. Its numbers differ from "final, seeds 0-2 only" only through the thread
  count during fine-tuning: psb C2-C5 F1 0.869 vs 0.866, C1 false events/day 14.5 vs 15.2; diffc and
  D1 agree to 3 decimals on F1.
- **safe_ft plain FT** (`RESULTS_safe_ft.md`, 3 threads, seeds 0-2): identical to seeds 0-2 here,
  as expected (same weights, same threads, same code path).
- **5-seed weight-averaging run** (`experiments/CONV_AE.md`): diffc_psb + SWA, 5 seeds, C2-C5
  F1 0.851, false alarms 1.21%, 20.4 attacks /23, 27.8 /35, 10.6 false events/day; psb_online
  (3 seeds) F1 0.868, 0.74%, 14.7 /23, 19.7 /35, 5.4 false events/day. Here: diffc 0.852, 1.10%,
  20.0, 27.2, 9.1; psb 0.866, 0.88%, 15.2, 20.6, 6.1. The diffc seeds 3-4 of that run were
  older weight files trained with a different thread setting, and psb now has 5 seeds instead
  of 3 (seed 3 raises the psb mean of FPR and false events).
- **Differences of about 0.005 F1 (and a few tenths of a false event/day) are noise** from seeds
  and thread count, not real changes. None of the numbers above changes a ranking.

## Recipe (every setting; nothing was tuned in this run)

| setting | value |
|---|---|
| data | SWaT normal v1 + attack v0; first 6 h of normal dropped; last 15% of normal = validation; P201, P403 excluded and constant sensors dropped (43 sensors); min-max scaling fitted on train |
| clients | 5 by time (`split_clients`), C1 dev, C2-C5 test |
| window | 60 s; training stride 10, validation / test stride 1 |
| model | `ConvAE`: Conv1d channels (64, 32), kernel 5, latent 16; input = number of channels in the data |
| training | 20 epochs, Adam lr 1e-3, batch 256, seed = run seed |
| SWA (diffc only) | average of the weights after epochs 11-20 (`weight_avg="swa"`) |
| difference channels (diffc) | lag 10 s, `x(t) - x(t-10)` inside each file, scaled by the largest absolute change on train |
| S2 rule | LIT + FIT sensors by tag name, continuous only: 12 channels (55 total) |
| D1 rule | every channel inferred `continuous` on train (`channel_profile`: more than 5 distinct values after rounding to 6 decimals): 25 channels (68 total) |
| alarm rule (psb) | per channel: error / its past-24 h median / its bar, bar strength 0.25; score = largest ratio; threshold = 99th percentile of validation scores; alarm when score > threshold |
| online fine-tuning | every 6 h, on the block's windows that stayed below the threshold, every 10th window (stride 10), at least 200 windows, mixed with the same number of replayed training windows; 3 epochs, lr 1e-4; plain (no safe-FT guards) |
| threads | `OMP_NUM_THREADS=3`, `torch.set_num_threads(3)` |
| seeds | 0, 1, 2, 3, 4 |
