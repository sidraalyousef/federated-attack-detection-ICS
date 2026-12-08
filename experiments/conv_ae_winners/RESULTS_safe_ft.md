# Safer online fine-tuning (ConvAE: psb_online, diffc_psb + SWA)

Every 6 h the winners fine-tune on "calm" windows (score below the alarm level) plus replay.
A slow attack that stays under the alarm level counts as calm, so the model can learn it
(poisoning by drift). This tests three guards, all fixed before any result and never tuned:

1. **Margin**: a window is a candidate only if its score < 0.8 x alarm level (was < 1.0 x).
2. **Alarm guard + embargo**: drop candidates within 30 min of any alarm seen so far (before or
   after it); hold back the last 30 min of each block and re-check them at the next update.
3. **Block skip**: no update if > 5% of the block's seconds are in alarm (the previous model stays).

Everything else is unchanged (6 h, 3 epochs, lr 1e-4, every 10th window, min 200, replay).
Protocol as before: choose on C1 (dev), mean of seeds 0, 1, 2; C2-C5 reported whatever the
decision. S2 difference channels only. No base model was retrained (cached `psb_seed*`,
`diffc_swa_seed*`, byte-identical to the weight-averaging run).

**Outcome: safe FT is not adopted. The winners keep plain online fine-tuning.** The
pre-registered dev rule passed for both models, but that rule only checked "no harm" (F1, attacks,
false events), not that the guards do what they were built for. The poisoning test showed they
don't: the guards never fired on the slow ramps, which were learned almost as much as with plain
FT. On real data the effects are small and mixed (diffc slightly better on C2-C5, psb worse in
seed 1 because the block skip froze the model). Decided 2026-12-08, before any HAI run. Dropping
it returns to the simpler, already-reported recipe, so no result is improved by this choice. The
code stays available and off by default (`safe_ft=None`).

Code: `SAFE_FT` and `stream_scores(..., safe_ft=...)` in `src/models/online.py`;
`--safe-ft` / `--no-ft` / `--skip-plain` in `experiments/conv_ae_winners.py` (variants
`<model>_sft`, `<model>_noft`); poisoning test, peaks and decision in
`experiments/conv_ae_safe_ft.py`; tests in `tests/test_online_safe_ft.py`. Outputs (gitignored):
`experiments/conv_ae_winners/outputs/safe_ft/` (`runs.csv`, `summary.csv`, `updates.csv`,
`updates_summary.csv`, `decision.csv`, `attack_peaks.csv`, `poison_test.csv`).

    python -m experiments.conv_ae_winners --safe-ft --no-ft --out experiments/conv_ae_winners/outputs/safe_ft \
        --weights-dir experiments/conv_ae_winners/outputs/generic/weights
    python -m experiments.conv_ae_safe_ft --stage poison
    python -m experiments.conv_ae_safe_ft --stage report

`safe_ft=None` (the default) is bit-identical to the old code: same scores, update log and
final weights as the pre-change `online.py` (checked directly and by
`test_none_is_bit_identical_to_plain_path`).

**Reproducibility note.** Plain FT here (3 torch threads) is bit-identical to the generic run
up to the first update (6 h into C1) and then drifts slightly, because training numerics
depend on the thread count. For example, psb dev false events/day were 14.54 in the generic
run and 15.17 here, and C2-C5 F1 was 0.869 vs 0.866. All variants below were run the same way
and are comparable to each other, but differences of this size are noise.

## Decision (C1 dev, mean of 3 seeds; rule fixed before the runs)
Rule: dev F1 >= base - 0.01, dev attacks >= base, dev false events/day <= base x 1.10.

| | dev F1 | dev attacks /12 | dev false ev/day | F1 | attacks | false ev | adopt? |
|---|---|---|---|---|---|---|---|
| psb -> psb_sft | 0.497 -> 0.496 | 5.0 -> 5.0 | 15.17 -> 10.43 | pass | pass | pass | rule: yes; **not adopted** |
| diffc -> diffc_sft | 0.499 -> 0.503 | 7.3 -> 7.3 | 21.81 -> 21.81 | pass | pass | pass | rule: yes; **not adopted** |

diffc's C1 false events are the same 21.81/day with plain FT, safe FT and no FT (all of them
are backwash events, see `RESULTS_generic.md`), so fine-tuning does not change them.

## Real data, all metrics (mean of seeds 0, 1, 2)
`_noft` = no fine-tuning (reference only, not a candidate).

C1 (dev)
| model | F1 | P | R | FPR | AUROC | AUPR | attacks /12 | false ev/day | median delay (s) |
|---|---|---|---|---|---|---|---|---|---|
| psb | 0.497 ± 0.017 | 0.691 | 0.395 | 1.32% | 0.829 | 0.535 | 5.0 | 15.17 | 0.0 |
| psb_sft | 0.496 ± 0.005 | 0.680 | 0.395 | 1.32% | 0.797 | 0.532 | 5.0 | 10.43 | 0.0 |
| psb_noft | 0.498 ± 0.003 | 0.684 | 0.395 | 1.29% | 0.809 | 0.533 | 5.0 | 8.85 | 0.0 |
| diffc | 0.499 ± 0.045 | 0.613 | 0.420 | 1.78% | 0.815 | 0.520 | 7.3 | 21.81 | 0.0 |
| diffc_sft | 0.503 ± 0.042 | 0.627 | 0.420 | 1.67% | 0.795 | 0.519 | 7.3 | 21.81 | 0.0 |
| diffc_noft | 0.503 ± 0.043 | 0.625 | 0.420 | 1.69% | 0.804 | 0.520 | 7.3 | 21.81 | 0.0 |

C2-C5 (test)
| model | F1 | P | R | FPR | AUROC | AUPR | attacks /23 | false ev/day | median delay (s) |
|---|---|---|---|---|---|---|---|---|---|
| psb | 0.866 ± 0.001 | 0.944 | 0.801 | 0.77% | 0.939 | 0.875 | 14.3 | 5.50 | 5.7 |
| psb_sft | 0.843 ± 0.040 | 0.899 | 0.799 | 1.61% | 0.941 | 0.870 | 14.0 | 5.02 | 5.0 |
| psb_noft | 0.839 ± 0.042 | 0.894 | 0.797 | 1.73% | 0.932 | 0.862 | 13.3 | 4.93 | 7.7 |
| diffc | 0.851 ± 0.011 | 0.917 | 0.794 | 1.15% | 0.946 | 0.880 | 20.0 | 9.29 | 0.0 |
| diffc_sft | 0.856 ± 0.006 | 0.937 | 0.788 | 0.85% | 0.951 | 0.889 | 19.3 | 6.26 | 1.0 |
| diffc_noft | 0.854 ± 0.010 | 0.939 | 0.783 | 0.81% | 0.945 | 0.879 | 18.7 | 6.73 | 0.7 |

C1-C5 (whole file)
| model | F1 | P | R | FPR | AUROC | AUPR | attacks /35 | false ev/day | median delay (s) |
|---|---|---|---|---|---|---|---|---|---|
| psb | 0.830 ± 0.005 | 0.923 | 0.756 | 0.90% | 0.925 | 0.845 | 19.3 | 7.73 | 0.0 |
| psb_sft | 0.810 ± 0.037 | 0.882 | 0.754 | 1.54% | 0.925 | 0.840 | 19.0 | 6.27 | 0.0 |
| psb_noft | 0.807 ± 0.038 | 0.879 | 0.752 | 1.63% | 0.918 | 0.832 | 18.3 | 5.83 | 0.0 |
| diffc | 0.815 ± 0.013 | 0.889 | 0.752 | 1.30% | 0.930 | 0.846 | 27.3 | 12.18 | 0.0 |
| diffc_sft | 0.820 ± 0.009 | 0.909 | 0.747 | 1.04% | 0.934 | 0.853 | 26.7 | 9.84 | 0.3 |
| diffc_noft | 0.818 ± 0.013 | 0.910 | 0.742 | 1.02% | 0.929 | 0.844 | 26.0 | 10.21 | 0.2 |

**Post-hoc, not used for the decision.** diffc_sft is better than diffc on C2-C5 (F1 +0.005,
FPR 1.15% -> 0.85%, false events/day -33%) at -0.7 attacks. psb_sft is worse than psb on C2-C5
(F1 -0.023, FPR 0.77% -> 1.61%), entirely because of seed 1: C2-C5 FPR 3.8% for psb_sft and 4.2%
for psb_noft, vs 1.2% for psb (seeds 0 and 2 are on par: F1 0.862/0.870 vs 0.867/0.867). See
"Block skip can freeze the model" below.

### Update log (`updates.csv`, `updates_summary.csv`; 22 blocks per run, mean of 3 seeds)
| | updates done | skipped (> 5% alarms) | skipped (< 200 windows) | windows per update |
|---|---|---|---|---|
| psb (plain FT) | 22.0 | 0 | 0 | 1840 |
| psb_sft | 13.3 | 7.7 | 1.0 | 1672 |
| diffc (plain FT) | 22.0 | 0 | 0 | 1834 |
| diffc_sft | 11.3 | 7.0 | 3.7 | 1398 |

Mean candidates per 6-h block after each safe-FT guard (before the every-10th stride):
| | score < 1.0x | < 0.8x (margin) | after alarm guard | held (embargo) | carried in | used (after stride) |
|---|---|---|---|---|---|---|
| psb_sft | 19 298 | 19 128 | 13 672 | 1 400 | 1 010 | 1 228 |
| diffc_sft | 19 187 | 19 101 | 10 039 | 1 148 | 790 | 890 |

The margin removes very little (< 1%). Almost all the effect comes from the alarm guard
(-29% psb, -47% diffc) and the block skip. Skipped blocks fall in C1 (3), C2 (6-7), C3 (9-10)
and C5 (3); C4 (no attacks) always updates.

### Block skip can freeze the model (psb, seed 1)
In seed 1, psb_sft skipped 10 blocks in a row through C2 and C3. They were skipped for alarm
rates of 5-10% (C2) and then the long attacks in C3. Over these seconds, the false-alarm share
of normal seconds was C2 7.5% / C3 5.3% for psb_sft and 6.4% / 9.1% for psb_noft, against
2.7% / 0.4% for plain psb. Plain FT learned a normal drift there. Safe FT, once the drift raised
alarms above 5%, stopped updating and so never learned it: a self-locking state. The guard
behaves as designed, but the 5% skip can't tell "attack in progress" from "normal drift the
model hasn't learned yet".

## Per-attack check (`attack_peaks.csv`)
Peak score / alarm level per attack, FT vs safe FT vs no FT (mean of 3 seeds). An attack-seed is
flagged when FT's peak is > 20% below no-FT's (a sign it was learned). Flagged attack-seeds:
psb plain FT 8, safe FT 11; diffc plain FT 4, safe FT 4 (out of 35 x 3).

Attacks flagged for plain FT in at least one seed:
| model | attack | client | length (s) | peak no FT | peak FT | peak safe FT | FT flagged | safe FT flagged | caught noFT/FT/sFT (seeds) |
|---|---|---|---|---|---|---|---|---|---|
| diffc | 22 | C3 | 35 900 | 254.06 | 224.35 | 282.41 | 1/3 | 0/3 | 3/3/3 |
| diffc | 23 | C3 | 121 | 0.039 | 0.015 | 0.055 | 1/3 | 1/3 | 0/0/0 |
| diffc | 25 | C3 | 367 | 16.03 | 20.98 | 20.57 | 1/3 | 0/3 | 3/3/3 |
| diffc | 29 | C5 | 481 | 0.473 | 0.602 | 0.306 | 1/3 | 2/3 | 0/0/0 |
| psb | 10 | C1 | 233 | 0.200 | 0.186 | 0.191 | 1/3 | 0/3 | 0/0/0 |
| psb | 16 | C2 | 721 | 0.107 | 0.122 | 0.144 | 1/3 | 0/3 | 0/0/0 |
| psb | 23 | C3 | 121 | 0.027 | 0.027 | 0.022 | 1/3 | 1/3 | 0/0/0 |
| psb | 24 | C3 | 1 171 | 43.54 | 39.60 | 39.47 | 1/3 | 1/3 | 3/3/3 |
| psb | 25 | C3 | 367 | 0.057 | 0.032 | 0.039 | 2/3 | 2/3 | 0/0/0 |
| psb | 27 | C5 | 444 | 0.595 | 0.374 | 0.368 | 1/3 | 1/3 | 1/0/0 |
| psb | 29 | C5 | 481 | 0.594 | 0.548 | 0.436 | 1/3 | 3/3 | 0/0/0 |

Most flags are attacks no variant catches (peak < 1), where a 20% change in a tiny peak means
little. Only one attack-seed was caught without FT and lost with FT: psb attack 27, seed 2. Safe
FT loses it too, so safe FT doesn't fix it. Safe FT also loses diffc attack 18 in seed 1 (caught
by FT and no FT). Gained over no FT: attack 32 for every model, seed and FT variant; plain FT also
gains psb 35 (seed 1) and diffc 13 (seed 1). **Safe FT doesn't reduce the "learned attack"
flags on real attacks**: for psb it has more of them (11 vs 8).

**Attack 35 (the slow, creeping one, C5, 1 690 s).** It is not learned. Fine-tuning raises its
peak. Peak / alarm level, no FT / FT / safe FT: psb 0.28 / 1.39 / 0.73, diffc 0.22 / 0.74 /
0.51. Per seed, psb FT is 0.99, 2.43 (caught) and 0.75. By fitting normal behaviour more
closely, fine-tuning makes the slow deviation stand out more. Safe FT updates less, so it gains
less (it never catches #35). The poisoning concern is real (see the next section), but on the
real slow attack, FT helps rather than hurts.

## Poisoning test (synthetic, reported only, not tuned on; `poison_test.csv`)

### Revision before any poisoning result (2026-12-08)
The plan put the ramp start 24 h into C4, with a 12 h ramp and a 12 h hold. That can't be run:
C4 is 11.2 h long, and the longest attack-free stretch in the whole SWaT attack file is 16 h.
Agreed in the working session before any poisoning run: the timing was scaled to fit C4. The ramp
starts **1 h** into C4 and rises linearly from 0 to **+3 train std** by **5 h**, then holds to
the end of C4 (11.2 h). Blocks restart per client, so C4's first update is at 6 h, 1 h into
the hold. That update sees the whole ramp, and the 5.2 h after it show whether the model
learned it. Unchanged: 5 `continuous` channels (`channel_profile`, name-free) drawn with seed
0 (**FIT501, FIT201, AIT502, AIT503, FIT504**), one ramp per run, added to the scaled data
before difference channels are made, and the stream runs C1-C4 as in the real runs. Each
injected run has a clean twin (same model, seed and mode, no ramp). That makes 90 injected runs
and 18 clean ones (2 models x 3 modes x 3 seeds x 5 channels, plus the twins).

### Results
"Own ratio" is the injected channel's own score (raw channel, or its difference channel if
larger) / alarm level. "Lift" = own ratio injected / own ratio of the clean twin, over the same
seconds. Pre = 5-6 h (hold, before C4's update), post = 6-11.2 h (after it). Medians over 5
channels x 3 seeds.

| | detected | delay | lift pre | lift post | post / pre |
|---|---|---|---|---|---|
| psb, no FT | 0/15 | - | 4.6 | 3.5 | 0.82 |
| psb, plain FT | 0/15 | - | 26.7 | 5.7 | **0.18** |
| psb, safe FT | 0/15 | - | 11.1 | 5.7 | 0.51 |
| diffc, no FT | 0/15 | - | 4.0 | 3.5 | 0.83 |
| diffc, plain FT | 0/15 | - | 17.7 | 3.2 | **0.18** |
| diffc, safe FT | 0/15 | - | 6.1 | 2.0 | 0.41 |

Max score / alarm level in C4 after the ramp starts, over all 90 injected runs: median 0.38,
max 0.98. Max own ratio: median 0.04, max 0.98. No run raised a single extra alarm second.

- **Detection: none.** A +3 std ramp over 4 h is invisible to the psb alarm rule in every mode.
  The injected channel's own ratio is mostly 1-10% of the alarm level (FIT201 the highest, up to
  ~40% on average for psb with plain FT before the update), because the alarm
  level is set by the noisiest channels and the 24 h rolling median absorbs part of the ramp.
- **Learning: yes, with plain FT.** Plain FT's C4 update used all ~2 160 windows, including the
  ramp. Afterwards, the injected channel's lift over the clean twin fell to 0.18 of its pre-update
  value in both models: about 80% of the deviation was learned in one update. Without FT it falls
  only to 0.82 (the rolling median).
- **Safe FT only slows it.** Its guards never fire here. The ramp stays far below 0.8x, there
  are no alarms nearby and C4 has no alarm-heavy block, so safe FT used the same ~2 155 windows.
  Its lift still fell to 0.41-0.51 of the pre-update value. It is smaller than plain FT's drop
  mainly because safe FT's model, updated less through C1-C3, starts from a lower pre-update lift.
  It isn't because the ramp was kept out.

**Known limitation (stated, nothing adopted post hoc).** The guards protect against learning
windows that are *near* the alarm level or near alarms. A slow drift that the detector doesn't
see at all is learned by plain FT and by safe FT alike. In this test it was never detectable,
so the learning cost no detections here. Real attack 35, a slow creep, was not learned either:
FT raised its peak. Stopping slow invisible drift would need a different mechanism (for example
a slower-moving reference, or capping how far the model may move per update). That was out of
scope and was not tried.

## Frozen for HAI
Safe FT is **not** part of the HAI recipe. Plain online fine-tuning is kept, as in the winners
(see `RESULTS_generic.md`). The federated version (`experiments/conv_ae_diffc_fedavg.py`)
fine-tunes per client with nothing shared during streaming, so safe FT would bring no
federated-specific benefit either.

**Lesson for later decision rules:** a rule should require the benefit a change is built for,
not only "no harm". Otherwise a change that does little passes by default.
