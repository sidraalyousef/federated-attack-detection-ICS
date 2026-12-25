# BATADAL: settings (DRAFT, not yet frozen)

Status: proposal for the team. No model has been run on BATADAL. Once agreed, change
the status line, commit, and only then run.

Base recipe: the current SWaT model, `diffc_psb` + SWA (`experiments/CONV_AE.md`; chosen
again on 19 Dec, see `conv_ae_wadi/NOTES.md`, Run 4). No median floor, no D1m.

## Data

- `python -m src.data_loaders.batadal` (simulated C-Town network, 1 row per hour).
- Normal year `dataset03`: first 85% train (7,447 h), last 15% validation (1,314 h).
- Test: all of `dataset04` (4,177 h, 7 attacks, 492 attack hours). Labels from the
  published attack table, not `ATT_FLAG`.
- Inputs: 36 channels (7 constant ones dropped) + 16 difference channels = **52**.
  Difference channels go to measured tank levels and flows, as on SWaT: `L_T1`-`L_T7`,
  `F_PU1, 2, 4, 6, 7, 8, 10, 11`, `F_V2`. No pressures, no on/off states.
- Min-max scaling and difference scaling fitted on training data only.

## Unchanged from SWaT

- ConvAE, 20 epochs, Adam 1e-3, batch 256, weight averaging (SWA) of epochs 11-20.
- psb alarm rule: each channel's error / its own rolling median / its bar (strength
  0.25); score = largest ratio; alarm above the 99th percentile of validation.
- Seeds 0, 1, 2 with `--threads 3`.

## Changed because one row is an hour, not a second

These are judgement calls, not tuned values.

| Setting | SWaT | BATADAL | Reason |
|---|---|---|---|
| Window | 60 rows | 24 | one day |
| Train stride | 10 | 1 | few rows |
| Difference lag | 10 rows | 1 | one hour; 10 hours would hide changes |
| Rolling median | 86,400 rows | 168 | one week, covers weekday/weekend |
| Minimum history for median | 600 rows | 24 | must be below 168 |
| Online fine-tuning interval | 21,600 rows | 336 | two weeks |
| Fine-tuning minimum windows | 200 | 200 | unchanged; 336 per block |
| Fine-tuning epochs, learning rate | 3, 1e-4 | 3, 1e-4 | unchanged |
| False-event merge gap | 60 rows | 1 | one hour |
| Late-alarm grace / recovery | 900 rows | 6 | six hours |
| Rows per day (false events/day) | 86,400 | 24 | |

## Reporting

- Three rows: model, constant rule (`src/eval/constant_rule.py`, on the 7 constant
  channels), and model + rule.
- Same metrics as SWaT (F1, precision, recall, FPR, AUROC, AUPRC, eTaPR, attacks
  caught, false events per day), plus alarmed hours for each attack.
- Also report a run without online fine-tuning.

## Federated

- 4 clients: four consecutive, equal pieces of the training hours. All use the same
  validation and test data.
- FedAvg, 20 rounds x 1 local epoch, SWA over rounds 11-20; then with 3
  personalisation epochs per client.
- Local-only and centralized models as references.

## Limits to state in the report

- Simulated data, one network, 7 attacks: one attack is 14% of the attack count.
- About 13 validation hours lie above a 99th-percentile threshold, so it is noisy.
- The test file and its attack times were explored (`experiments/batadal_eda/`) before
  these settings were written. No setting was picked from attack behaviour.
- The clients are time slices of one plant, not separate plants.

## Code needed before running

- Make the row-based constants arguments, keeping SWaT defaults: rolling median and its
  minimum history (`src/eval/adaptive.py`), update interval (`src/models/online.py`),
  event gap, recovery and rows per day (`src/eval/recovery.py`, `late_alarms.py`).
- Window 24 and stride 1 in the federated code (`src/federated/fedavg.py` fixes 60).
- A run script `experiments/conv_ae_batadal.py`.
