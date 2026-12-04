# LSTM-AE versions of the two kept models: results

`experiments/lstm_ae_winners.py` runs the two models of `experiments/CONV_AE.md` with `LSTMAE` in place of
`ConvAE`. Everything else is shared with `experiments/conv_ae_winners.py`: input channels, psb alarm rule,
online fine-tuning every 6 h, metrics and protocol (C1 = development, C2-C5 = held-out test).

| | lstm_psb | lstm_diffc |
|---|---|---|
| Input | 43 sensors | 43 sensors + 12 lag-10 differences (LIT, FIT) = 55 channels |
| Model | `LSTMAE(43)`, hidden 64, latent 16 | `LSTMAE(55)`, hidden 64, latent 16 |
| Training | 20 epochs, Adam 1e-3, batch 256 | the same + SWA of epochs 11-20 |
| Alarm rule | psb (24 h per-sensor median, bar strength 0.25, validation p99) + online fine-tuning | the same, over 55 channels |

No setting was tuned for the LSTM: model size is the LSTM baseline, training settings are the ConvAE ones.
Seeds 0, 1, 2. About 25-30 min training and 40-50 min streaming per run on a laptop CPU (3 runs in parallel).

```bash
python -m experiments.lstm_ae_winners                 # both models, seeds 0 1 2
```

## Results, C2-C5 (held-out test), mean ± std over 3 seeds

| | raw F1 | eTaPR F1 | false alarms (FPR) | attacks /23 | attacks /35 (whole file) | false events/day | median delay (s) |
|---|---|---|---|---|---|---|---|
| lstm_psb | 0.857 ± 0.011 | 0.542 ± 0.057 | 0.83% ± 0.23 | 14.7 ± 0.6 | 21.3 | 12.9 ± 5.9 | 31 |
| lstm_diffc | 0.842 ± 0.025 | 0.531 ± 0.115 | 1.62% ± 1.00 | 20.7 ± 1.2 | 29.0 | 21.4 ± 18.3 | 6 |

Per seed (C2-C5):

| | seed | raw F1 | FPR | attacks /23 |
|---|---|---|---|---|
| lstm_psb | 0 / 1 / 2 | 0.853 / 0.848 / 0.869 | 0.87% / 1.04% / 0.58% | 14 / 15 / 15 |
| lstm_diffc | 0 / 1 / 2 | 0.845 / 0.865 / 0.816 | 1.49% / 0.70% / 2.68% | 20 / 20 / 22 |

C1 (development client): lstm_psb raw F1 0.562, lstm_diffc 0.511. Random scores: raw F1 0.019.

## Comparison with the ConvAE

ConvAE numbers are the ones reported in `experiments/CONV_AE.md` (psb_online 3 seeds, diffc_psb + SWA 5 seeds),
not re-run here.

| C2-C5 | raw F1 | FPR | attacks /23 | attacks /35 | false events/day |
|---|---|---|---|---|---|
| ConvAE psb_online | 0.868 | 0.74% | 14.7 | 19.7 | 5.4 |
| **LSTM psb** | 0.857 | 0.83% | 14.7 | 21.3 | 12.9 |
| ConvAE diffc_psb + SWA | 0.851 | 1.21% | 20.4 | 27.8 | 10.6 |
| **LSTM diffc + SWA** | 0.842 | 1.62% | 20.7 | 29.0 | 21.4 |

## What this shows

- **The rate-of-change channels carry over to the LSTM.** They raise attacks caught from 14.7 to 20.7 of 23
  (21.3 to 29.0 of 35 over the whole file) and cut the median detection delay from 31 s to 6 s, at the same raw
  F1. The gain comes from the input, not from the network type.
- **LSTM and ConvAE are close on detection.** Raw F1 is within about 0.01 and attacks caught are the same or
  slightly higher for the LSTM, but the LSTM raises more false alarms: about twice the false events per day
  (12.9 vs 5.4 and 21.4 vs 10.6), even where the FPR gap is small.
- **SWA did not make the LSTM as stable as it made the ConvAE.** lstm_diffc FPR ranges from 0.70% to 2.68% over
  three seeds (seed 2 is the outlier). Seed sensitivity of the per-sensor bars remains the LSTM's weak point,
  as already seen in `experiments/lstm_ae_tuning/RESULTS.md`.
- **Choice:** lstm_psb if false alarms matter most, lstm_diffc if catching more attacks matters most, the same
  trade-off as for the ConvAE. The ConvAE is about as accurate, has fewer false alarms and trains about 2x faster,
  which matters for federated training.

## Limits

- 3 seeds; the false-alarm numbers vary a lot between seeds (lstm_diffc FPR std 1.0 points).
- The ConvAE numbers come from its own runs (diffc with 5 seeds), not from the same session.
- SWaT has been used for many rounds of choices, so these are development results (see `CONV_AE.md`).
- Model size was not tuned for this setup; the tuning run picked hidden 128 / latent 32 by validation loss
  (`--hidden 128 --latent 32`), which would roughly double the training time.
