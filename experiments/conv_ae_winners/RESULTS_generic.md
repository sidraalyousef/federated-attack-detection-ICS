# Name-free channel rules and transient bars (ConvAE: psb_online, diffc_psb + SWA)

Two changes that would let the winners run on any plant without reading tag names. Rules and
constants were fixed before any result; choices are made on C1 (dev), mean of seeds 0, 1, 2;
C2-C5 is reported whatever the decision. SWaT stays a development set.

**Outcome: neither change is adopted for SWaT.** The SWaT recipe stays as it is (S2 difference
channels, psb bars). **D1** is frozen as the difference rule for HAI/WADI, where names cannot
be used (revised from the plan's D2 on 2026-12-08, before any HAI run; see "Revision" below).

Code: `src/data_loaders/channel_profile.py` (kinds, responsiveness, switch events, D1/D2),
`src/eval/transient.py` (links, masks, transient bars), `stream_scores(..., transient=...)`
in `src/models/online.py`, `--diff-rule` / `--transient` in `experiments/conv_ae_winners.py`,
and tables and decisions in `experiments/conv_ae_generic.py`. Outputs are in
`experiments/conv_ae_winners/outputs/generic/` (gitignored).

    python -m experiments.conv_ae_generic --stage profile
    python -m experiments.conv_ae_winners --out experiments/conv_ae_winners/outputs/generic --transient
    python -m experiments.conv_ae_winners --out experiments/conv_ae_winners/outputs/generic --models diffc --diff-rule D2
    python -m experiments.conv_ae_generic --stage report

Weights: psb and diffc + SWA (S2) were reused from the weight-averaging run (`psb_seed*`,
`diffc_swa_seed*`). The S2 baselines here reproduce the published numbers (psb C2-C5 F1 0.869,
FPR 0.75%, 14.7/23, 5.5 false events/day). diffc_D1 and diffc_D2 were trained new (seeds 0-2).

## Part A: channel kinds from the data

### A2. Inferred kinds vs the old name-based kinds (`channel_profile.csv`)
All MV/P/UV that vary on train are `discrete` (2-3 values). All LIT/FIT/PIT/DPIT/AIT are
`continuous`. There are 6 mismatches, all with the same cause: **P102, P204, P206, P402, UV401,
P501** have 1 distinct value (std 0) on train, so they are `constant`. They are kept as features
because they vary in the attack file. No threshold was changed.

Responsiveness (lag 10): levels are slow (LIT101 0.027, LIT301 0.029, LIT401 0.031). Most
analysers are slow (0.012-0.049), except AIT202 (0.125) and AIT504 (0.140). Flows are fast
(0.14-0.96).

### A3. Difference-channel sets (`diff_sets.csv`)
| rule | channels | vs S2 (12 LIT/FIT) |
|---|---|---|
| S2 | FIT101 LIT101 FIT201 FIT301 LIT301 FIT401 LIT401 FIT501-504 FIT601 | - |
| D1 (25) | every continuous channel | + 9 AIT, DPIT301, PIT501-503 |
| D2 (15) | continuous, responsiveness >= 0.05 | - LIT101/301/401; + AIT202, AIT504, DPIT301, PIT501-503 |

Both sets differ from S2, so diffc was retrained with each.

**Decision (C1 dev, 3 seeds; the rule is F1 >= S2 - 0.01, FPR <= S2 + 0.2 pp, attacks >= S2 - 1):**

| | dev F1 | dev FPR | dev attacks /12 | pass? |
|---|---|---|---|---|
| diffc (S2) | 0.499 | 1.78% | 7.33 | - |
| diffc_D2 | 0.468 | 1.64% | 4.00 | **no** (F1 -0.031, attacks -3.3) |
| diffc_D1 | 0.501 | 2.27% | 8.00 | **no** (FPR +0.49 pp) |

S2 is kept for SWaT. On SWaT, D2 loses the level differences, which is what costs attacks.
D1 keeps them but adds noisy analyser and pressure differences, which costs false alarms. For
HAI/WADI the frozen rule is **D1** (see "Revision" below).

## Part B: transient bars

### B5. Links, and how much of the time is "transient"
- **Backwash check: passes.** P602, MV301 and MV303 link most strongly to P602 (lift ~400),
  FIT601 (~160), MV301 and MV303, in every seed.
- **The links are not selective.** 11 actuators switch >= 5 times in validation, and each one
  links to 20+ channels (about 250 links per seed). SWaT actuators switch together (the stage-1/2
  pumps and valves, the stage-3 UF cycle), so the lift >= 1.5 rule picks up most of the plant.
  33/43 channels (psb) and 39/55 (diffc) get their own transient bar.
- Seconds in transient mode (any channel): **29.8%** of validation, 32.7% of C1, 31.8% of
  C2-C5. Channels transient > 30% of the time (flagged): 13 (psb) and 11 (diffc) on average per
  seed (`transient_share.csv`).

### B4. Known risk: attacks that switch actuators
On average, 49% of attack seconds have some channel in transient mode. At the peak of the
baseline score, the channel that set the score was transient for 49/105 (psb) and 41/105
(diffc) attack-seeds. **No attack caught by a baseline was lost with transient bars** (0 for
psb, 0 for diffc). 5 and 4 attack-seeds were gained (`attack_transient_check.csv`).

### False events/day, backwash-related vs other (mean of 3 seeds)
| | C1 all | C1 backwash | C1 other | C2-C5 all | C2-C5 backwash | C2-C5 other |
|---|---|---|---|---|---|---|
| psb | 14.54 | 14.54 | 0.00 | 5.50 | 4.93 | 0.57 |
| psb_tb | 14.54 | 12.96 | 1.58 | 4.64 | 3.89 | 0.76 |
| diffc | 21.81 | 21.81 | 0.00 | 9.29 | 9.00 | 0.28 |
| diffc_tb | 21.81 | 21.81 | 0.00 | 8.62 | 8.34 | 0.28 |

### B6. Decision (C1 dev, 3 seeds; the rule is false events/day -15%, no attack lost, F1 >= base - 0.01)
| | dev false events/day | drop | dev attacks /12 | dev F1 | keep? |
|---|---|---|---|---|---|
| psb -> psb_tb | 14.54 -> 14.54 | 0% | 5.0 -> 6.0 | 0.498 -> 0.523 | **no** |
| diffc -> diffc_tb | 21.81 -> 21.81 | 0% | 7.3 -> 7.7 | 0.499 -> 0.541 | **no** |

Why the backwash events stay: in C1, the transient bar was already in use at the peak of almost
every false event (diffc: 69/69 events, all set by d10_FIT601; psb: 40/46, mostly MV303, FIT601,
P602). The C1 backwash spikes are larger than any spike in validation's transient periods, so
even the looser q99 bar (with strength 0.25) does not cover them. With 0.25 strength, a bar
ratio of ~3-4x still needs a raw ratio far above what validation showed.

## All variants, C2-C5 (test, 3 seeds; reported whatever the decision)
| model | F1 | P | R | FPR | AUROC | AUPR | attacks /23 | /35 | false ev/day | median delay (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| psb | 0.869 | 0.945 | 0.805 | 0.75% | 0.939 | 0.876 | 14.7 | 19.7 | 5.50 | 10.3 |
| psb_tb | 0.874 | 0.944 | 0.814 | 0.79% | 0.940 | 0.881 | 15.3 | 21.3 | 4.64 | 16.8 |
| diffc (S2) | 0.851 | 0.917 | 0.794 | 1.15% | 0.946 | 0.880 | 20.0 | 27.3 | 9.29 | 0.0 |
| diffc_tb | 0.858 | 0.921 | 0.804 | 1.10% | 0.947 | 0.885 | 21.0 | 28.7 | 8.62 | 3.5 |
| diffc_D2 | 0.842 | 0.906 | 0.787 | 1.34% | 0.934 | 0.852 | 15.3 | 19.3 | 12.23 | 12.3 |
| diffc_D1 | 0.827 | 0.857 | 0.799 | 2.14% | 0.944 | 0.855 | 20.0 | 28.0 | 21.04 | 0.0 |

C1 (dev) numbers for every variant are in `summary.csv`.

**Post-hoc, not used for any decision:** on C2-C5, transient bars are slightly better for both
models (F1 +0.005/+0.008, -16%/-7% false events/day, +0.7/+1.0 attacks). The pre-registered dev
rule rejected them, so they are not adopted.

## Frozen recipe for HAI (written before any HAI run)
- Kinds: the A1 rule (constant / 2-5 values = discrete / > 5 = continuous, on train, rounded to
  6 decimals).
- Difference channels: **D1** (every `continuous` channel), lag 10. S2 can't be used on HAI
  because it selects by SWaT tag names (LIT/FIT).
- Transient bars: **off** (not kept on SWaT).
- Everything else as the winners: psb bar strength 0.25, alarm level = validation q99, online
  fine-tuning every 6 h (3 epochs, lr 1e-4, replay), SWA over epochs 11-20 for diffc.
- Online fine-tuning: **plain**, as in the winners. The safe-FT guards (`safe_ft` in
  `src/models/online.py`) are **not used** (decided 2026-12-08, before any HAI run; see
  `RESULTS_safe_ft.md`): the poisoning test showed they don't stop slow drift being learned,
  which was their purpose, and for psb the block skip can freeze the model during long drift.
  Known limitation, stated for both datasets: online fine-tuning can absorb slow drift that the
  detector doesn't see.
- On HAI, only training and label-free calibration are allowed. Nothing changes after seeing
  HAI attack results.

### Revision (2026-12-08, before any HAI run)
The plan pre-set D2 as the HAI rule. That default was chosen before any result. It is replaced
by **D1**, based only on SWaT evidence (C1 dev): D2 lost 3.3 of 12 dev attacks versus S2
(4.0 vs 7.3), while D1 caught at least as many (8.0) at the cost of a higher false-alarm rate
(FPR +0.49 pp). The diffc model is meant as the high-recall option (psb covers the low-false-alarm
side), so the rule that keeps attack detection is preferred. No HAI result was seen. The decision
uses SWaT, which is the development set.

Expected cost, stated up front: on SWaT C2-C5, D1 roughly doubles the false alarms of S2
(FPR 2.14% vs 1.15%, 21.0 vs 9.3 false events/day) at the same attack count (20/23), so a high
false-alarm rate on HAI is anticipated.

Reporting: diffc + D1 is the identical model on both datasets (SWaT numbers above: F1 0.827,
FPR 2.14%, 20.0/23 and 28.0/35 attacks). diffc + S2 is reported for SWaT as the plant-specific
variant (it uses domain knowledge of which tags are levels and flows).
