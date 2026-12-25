# BATADAL: preprocessing and exploratory analysis

Numbers come from `python experiments/batadal_eda.py`; preprocessing is
`python -m src.data_loaders.batadal`. Data: https://www.batadal.net/data.html
(cite Taormina et al., "The Battle of the Attack Detection Algorithms", JWRPM 2018).

## The dataset
- Simulated (EPANET) water distribution network, C-Town. One row per hour.
- `dataset03`: one year of normal operation (8,761 h). `dataset04`: about six months
  (4,177 h) with 7 attacks. The separate official test set is not available to us yet.
- 43 channels: 7 tank levels, 12 flows, 12 pump/valve states, 12 pressures. No missing values.

## Preprocessing
- Normal year split in time: 7,447 h train, 1,314 h validation. Test: all of `dataset04`.
- 7 channels constant in training are not model inputs (PU1 always on; PU3, PU5, PU9 always off).
  Their raw values are saved for a "should stay constant" rule. 36 channels remain.
- Min-max scaling fitted on training only. Window 24 h, stride 1.
- Labels use the published attack table (492 h). `ATT_FLAG` marks only 219 of them
  (all inside the table's windows) and none of attacks 2 and 7.

## Findings
- **Stable:** monthly means over the normal year stay flat (0.417-0.423 on a 0-1 scale).
  Normal hours of the 2016 file look like the 2014 year (largest mean shift 0.18 std, at P_J280).
- **Short memory:** neighbouring hours are related (0.60-0.98 across tank levels), but only
  L_T3 repeats clearly day to day (0.94); the other tanks do not (-0.37 to 0.35).
- **Redundancy:** 14 channel pairs have |r| > 0.99, mostly a pump's flow and its on/off state.
- **Attacks mostly stay in range:** 1.6% of values in attack hours leave the normal-year range,
  against 0.4% in normal hours.

| Attack | Hours | Most visible change |
|---|---|---|
| 1 | 50 | rarely used pump PU11 switches on |
| 2 | 24 | little: no channel's average moves by more than 1 std |
| 3 | 60 | tank T1 rises above its normal maximum |
| 4 | 94 | small shifts in pressures |
| 5 | 60 | rarely used pump PU6 switches on |
| 6 | 94 | PU6 on, much of the time |
| 7 | 110 | little: mainly pressure P_J280 |

## Caution
The attack table above comes from looking at the test file. Do not use it to choose
channels, window length, thresholds or other model settings.
