# LSTM-AE tuning: results

Six LSTM-AE variants, each trained from scratch (seed 0, all 43 sensors, 40,234 normal windows) and scored on the
5 time-based clients with two rules. Pooled over all clients.

Reproduce (from the repo root; training takes 30 to 70 min per variant on a laptop CPU):

```bash
python -m experiments.lstm_ae_tuning --variants base long wide deep --threads 4
```

The denoising variants (`noise_0.05`, `sensormask_0.1`, `wide_noise`) used `train_ae` noise options that were
later removed from `src/models/conv_ae.py` because they did not help either model. They were run on `main` at
`4e6195c` (before that cleanup) and cannot be rerun on the current code. The LSTM models we keep are in
`experiments/lstm_ae_winners.py`.

`fixed`: window MSE, one threshold = 99th percentile of validation (the old rule).
`psb_dynamic`: Sid's drift-robust rule (`src/eval/adaptive.py`): each sensor's error divided by its own past-24 h
median, largest ratio, one bar per sensor (strength 0.25). No labels and no weight updates at test time.

## Variants

| Variant | Change | Params | Val loss |
|---|---|---|---|
| base | hidden 64, latent 16, 30 epochs | 66,107 | 0.0031 |
| long | 60 epochs | 66,107 | 0.0025 |
| wide | hidden 128, latent 32 | 234,571 | **0.0023** |
| deep | 2 layers, dropout 0.1 | 132,667 | 0.0065 |
| noise_0.05 | Gaussian input noise, std 0.05 | 66,107 | 0.0031 |
| sensormask_0.1 | a sensor zeroed in 10% of windows | 66,107 | 0.0061 |

## Test results (sensitivity, not used for selection)

| Variant | Rule | Raw F1 | eTaPR F1 | AUROC | FPR | Worst client FPR | Attacks |
|---|---|---|---|---|---|---|---|
| base | fixed | 0.259 | 0.120 | 0.828 | 0.754 | 1.000 | 33/35 |
| base | psb_dynamic | 0.770 | 0.421 | 0.908 | 0.025 | 0.066 | 20/35 |
| long | psb_dynamic | 0.777 | 0.406 | 0.887 | 0.025 | 0.070 | 21/35 |
| wide | psb_dynamic | 0.803 | 0.438 | 0.924 | 0.022 | 0.031 | 26/35 |
| deep | psb_dynamic | 0.792 | 0.407 | 0.931 | 0.020 | 0.031 | 25/35 |
| noise_0.05 | psb_dynamic | 0.823 | 0.480 | 0.922 | 0.012 | 0.023 | 21/35 |
| sensormask_0.1 | psb_dynamic | 0.714 | 0.298 | 0.925 | 0.057 | 0.104 | 23/35 |

`fixed` is about 0.26 raw F1 with FPR about 0.75 for every variant (see `outputs/results.csv`).
"Attacks" is lenient (any flagged second), so use it as a rough guide only.

## What this shows

- **The scoring rule matters far more than the model.** Every variant goes from raw F1 about 0.26 (fixed threshold,
  FPR 0.75) to 0.71 to 0.82 with the drift-robust rule, and FPR falls to 0.01 to 0.06. Differences between variants are
  small next to that jump.
- **Selected by validation loss only: `wide`** (0.0023, 4x the parameters). It is also solid on test (raw F1 0.803,
  26/35 attacks, worst-client FPR 0.031), but it is not the best test F1, and the choice was not made on that.
- More epochs (`long`) lowers validation loss (0.0031 to 0.0025) but barely changes detection: it reconstructs normal
  data better, not attacks worse. Width helped more than length.
- **Denoising with input noise** gives the best raw F1 (0.823), eTaPR (0.480) and lowest FPR (0.012) at the same
  validation loss as base, so it is a cheap gain. Sensor masking hurts (0.714, FPR 0.057): zeroing a sensor teaches the
  model to ignore it, which fits badly with the per-sensor bars.
- Every variant misses 9 to 15 attacks. Earlier analysis showed most missed attacks are invisible to the model
  (score below 0.7 of the threshold), so model tuning cannot recover them.

## Combined model over 3 seeds: wide + noise_0.05

Hidden 128, latent 32, input noise 0.05, 30 epochs, `psb_dynamic`, seeds 0, 1, 2
(`--variants wide_noise --pipelines psb_dynamic --seed S --out .../seeds/seedS`).

| Seed | Val loss | Raw F1 | eTaPR F1 | AUROC | FPR | Worst client FPR | Attacks |
|---|---|---|---|---|---|---|---|
| 0 | 0.0024 | 0.773 | 0.381 | 0.922 | 0.032 | 0.050 | 28/35 |
| 1 | 0.0022 | 0.732 | 0.333 | 0.920 | 0.045 | 0.103 | 26/35 |
| 2 | 0.0023 | 0.800 | 0.397 | 0.926 | 0.023 | 0.033 | 24/35 |
| **Mean ± std** | 0.0023 ± 0.0001 | **0.768 ± 0.034** | 0.371 ± 0.033 | 0.923 ± 0.003 | 0.033 ± 0.011 | 0.062 ± 0.037 | |

- **The combination did not add up.** On seed 0, wide alone gave raw F1 0.803 and noise alone 0.823; together 0.773.
  The mean over three seeds (0.768) is no better than base (0.770, one seed).
- **Seed-to-seed spread is as large as the differences between variants.** Raw F1 ranges 0.732 to 0.800 for one
  configuration (std 0.034, eTaPR std 0.033). The 0.02 to 0.05 gaps in the table above, including `noise_0.05` being
  best, are therefore not reliable from one seed. Only the large effects hold: fixed to dynamic rule (0.26 to about
  0.77), and sensor masking being worse.
- Validation loss is stable across seeds (0.0022 to 0.0024), so the unstable part is how the per-sensor bars react to
  small differences in the trained weights, not the training itself.
- AUROC is steady (0.922 to 0.926), so the ranking of seconds is consistent; the variance comes from the thresholds.

## Limits

- Single seed for the six-variant table above (seed 0). The gaps between base, long, deep and wide (about 0.02 to 0.03 F1) are within what a second seed could
  change; only the fixed to dynamic jump and the sensormask drop are clearly larger than that.
- Only the combined model has 3 seeds; base, wide and noise_0.05 alone would need the same seeds for a fair comparison.
- `psb_online` (label-free fine-tuning) was not run here.
