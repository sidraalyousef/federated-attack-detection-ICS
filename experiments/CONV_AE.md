# ConvAE: the two models we use

Everything else we tried on the ConvAE (robust z-scores, regularization, per-stage models, hybrid
scores, persistence, other sensor aggregations, rolling IQR, separate alarm levels, the backwash
gate, seed ensembles, EMA, robust level estimators) has been moved out of the repo into
`ConvAE_tested_notused/` next to the repo folder, with its reports. Why each one was dropped is
written up in the ConvAE document (Parts 3-7). The old experiment branches are kept as history.

`experiments/conv_ae_centralized.py` stays: it is the plain ConvAE baseline (one shared score,
fixed threshold) with experiment tracking, and the LSTM experiment reuses its result helpers.
It is a baseline, not one of the two models below.

## The models

| | psb_online (winner) | diffc_psb + SWA (high-recall alternative) |
|---|---|---|
| Input | the 43 SWaT sensors | the 43 sensors + 12 rate-of-change channels (lag-10 differences of the LIT and FIT sensors) |
| Model | `ConvAE(43)` | `ConvAE(55)` |
| Training | 20 epochs, Adam 1e-3, batch 256 | the same, with stochastic weight averaging of epochs 11-20 (`train_ae(..., weight_avg="swa")`) |
| Alarm rule | psb: each sensor's error / its own past-24 h median / its bar (bar strength 0.25); score = largest ratio; alarm above the validation 99th percentile | the same, over all 55 channels |
| Online fine-tuning | every 6 h on windows below the threshold, with replay of training windows | the same |

Code: `src/models/conv_ae.py` (model, training, SWA), `src/models/online.py` (`stream_scores`),
`src/eval/adaptive.py` (the psb rule), `src/data_loaders/differences.py` and
`src/data_loaders/channel_kinds.py` (difference channels: continuous levels and flows only),
`src/eval/late_alarms.py` and `src/eval/recovery.py` (late-alarm view, detection delay, false
alarm events per day).

## Run

    python -m experiments.conv_ae_winners                          # both models, seeds 0 1 2
    python -m experiments.conv_ae_winners --models psb --seeds 0   # quick run

Outputs go to `experiments/conv_ae_winners/outputs/` (gitignored): `runs.csv` (every metric, per
model, seed and split), `summary.csv` (mean ± std), scores and weights.

## Results so far (development results on SWaT, held-out clients C2-C5)

| | raw F1 | false alarms | attacks /23 | attacks /35 (whole file) | false events/day |
|---|---|---|---|---|---|
| psb_online (3 seeds) | 0.868 | 0.74% | 14.7 | 19.7 | 5.4 |
| diffc_psb + SWA (5 seeds) | 0.851 | 1.21% (worst seed 1.61%) | 20.4 | 27.8 | 10.6 |

Protocol: settings chosen on client C1 (and checked on C1 + C2), reported on C2-C5. SWaT has been
used for many rounds of choices, so these are development results; the final, frozen test is
planned on a new dataset (WADI or HAI). diffc_psb + SWA narrowly missed its pre-registered dev
rule (dev F1 0.003 below the floor) and was kept as a development choice.

## Federated use

Both models train with FedAvg like the other autoencoders (`train_ae` / `score_windows`). The
alarm rule and online fine-tuning are fitted locally on each client's own validation data. For
diffc_psb, each client computes its own differences; the clients must agree on the scaling of
the inputs (min-max of the sensors and the largest change of each difference channel).
