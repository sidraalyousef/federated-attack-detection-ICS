# New model versions on WADI.A1, model only (19 Dec 2026)

Data as in `conv_ae_wadi` (cleaning in `src/data_loaders/wadi.py`, 2B_AIT_002_PV excluded, D1m = 151
channels, W1 = whole attack file). No constant-channel rule. Each version trained on WADI with the
settings of its SWaT script (`experiments/conv_ae_wadi_variants.py`); nothing tuned on WADI.

| version | point F1 | precision | recall | FPR | AUROC | AUPRC | eTaPR F1 | attacks | with grace | false ev/day | seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| version 2 (1 s) | 0.136 | 0.336 | 0.086 | 1.1% | 0.729 | 0.203 | 0.080 | 2/14 | 5.3 | 18.0 | 3 |
| downsampled (k = 10) | **0.314** ± 0.028 | 0.397 | 0.262 | 2.4% | 0.684 | **0.258** | **0.246** | **5.3/14** | 5.3 | **2.8** | 3 |
| masked (8 groups) | 0.155 ± 0.015 | 0.397 | 0.096 | 0.9% | **0.758** | 0.214 | 0.113 | 3/14 | 4.3 | 18.4 | 3 |
| augmentation (default) | 0.147 | 0.378 | 0.091 | 0.9% | 0.707 | 0.195 | 0.080 | 4/14 | 7 | 18.6 | 1 (stopped) |

Attacks caught (seeds out of 3): version 2: 3, 7. Masked: 2, 3, 7. Downsampled: 2, 3, 7, 10 in all
seeds, 11 and 14 in 2 of 3.

- Downsampling is the only change that moves WADI: F1 more than doubles, attacks caught x2.7 and false
  events drop from 18 to under 3 per day. Its FPR is higher (2.4%) because each alarm covers whole
  10 s blocks, but alarms come in far fewer, longer events. AUROC drops a little, so the gain comes from
  steadier scores turning into cleaner alarms, not from better ranking.
- On SWaT the same change costs a lot (C2-C5 F1 ~0.65 vs 0.83, FPR 10-19%: `conv_ae_ds/`), so it is a
  trade-off between plants, not a free win.
- Masked has the best ranking (AUROC 0.758) but alarms like version 2. Augmentation changes little.
- Published WADI F1 without point adjustment for comparison: plain AE 0.34 (GDN paper, 10 s data),
  USAD 0.232, GDN 0.57.
