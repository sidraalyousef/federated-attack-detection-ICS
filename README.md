# Federated Attack Detection on Industrial Control Systems (ICS)

Graduation project (ENS491/492) — federated learning for cyberattack / anomaly detection on
industrial control system infrastructure, using the **SWaT**, **WADI**, and **HAI** testbed
datasets.

**Team:** Sedra Alyousef (Sid), Salma Tubail, Fowzi Hindi

## Project overview

The project spans two semesters:

- **Semester 1 — Design phase** (9 weeks): data exploration, methodology
  selection, proposal.
- **Semester 2 — Implementation phase** (14 weeks): model implementation, federated setup,
  evaluation, and a **live running demo** (not just offline results).

### Approach

- **Models:** LSTM and convolutional autoencoders (chosen over heavier graph-based approaches
  like GDN/MTAD-GAT for tractability within the project timeline). A tiny linear /
  one-hidden-layer autoencoder (`src/models/linear_ae.py`, `LinearAE`) is the cheap baseline
  (a linear AE learns about the same subspace as PCA, but FedAvg can average it) and the
  placeholder model for the Flower simulation. All three train on normal windows only with
  `train_ae`, score windows by reconstruction error with `score_windows`, and move their
  weights to/from Flower as NumPy arrays with `get_parameters` / `set_parameters`.
  For the by-stage split, where every client has a different number of sensors, `StageAE`
  (`src/models/stage_ae.py`) keeps per-stage input/output layers on the client and shares only
  a common core: clients send `get_parameters(model, shared_keys(model))` and plain FedAvg
  averages it. The local layers (`local_keys(model)`) never leave the client.
- **Datasets:** SWaT and WADI as the primary training/evaluation sets, with HAI used to test
  generalization across a different testbed.
- **Federated setup:** clients train locally on partitioned data; a server aggregates model
  updates (FedAvg-style, to be refined during implementation) without centralizing raw sensor
  data.

See [`docs/literature-review.md`](docs/literature-review.md) for the paper summaries and
related-work framing this project builds on.

## Repository structure

```
├── data/
│   ├── raw/                          # SWaT/WADI/HAI raw data (NOT committed — see Data access below)
│   │   ├── swat/                     # SWaT_Dataset_Normal_v1.csv, SWaT_Dataset_Attack_v0.csv
│   │   ├── wadi/
│   │   └── hai/
│   └── processed/                    # cleaned/windowed data (NOT committed)
├── notebooks/                        # exploratory analysis, per-dataset EDA
│   ├── 01_swat_eda.ipynb             # exploratory analysis of SWaT
│   └── 02_swat_preprocessing.ipynb   # visual check of the preprocessing output
├── src/
│   ├── __init__.py       
│   ├── models/                       # LSTM, conv- and linear-autoencoder model definitions
│   ├── federated/                    # client/server logic, aggregation strategies
│   ├── data_loaders/                 # dataset loading, preprocessing, windowing
│   │   ├── preprocessing.py          # load, drop constant sensors, scale, window
│   │   └── PREPROCESSING.md          # how to run it
│   └── eval/                         # metrics (including PA / PA%K scoring per evaluation-rigor lit)
│       ├── __init__.py   
│       ├── metrics.py   
│       └── README.md    
├── tests/                            # unit tests, mirrors src/
│   ├── __init__.py       
│   └── test_metrics.py  
├── experiments/                      # run configs, scripts, results tracking
│   └── CONV_AE.md                    # the two ConvAE models we use, and how to run them
├── docs/                             # proposal, literature review, progress reports
├── requirements.txt
└── README.md
```

## Data access

SWaT, WADI, and HAI require a signed access request:
- **SWaT / WADI**: request access via iTrust (SUTD) — https://itrust.sutd.edu.sg/itrust-labs_datasets/
- **HAI**: available from the HAI testbed maintainers' repo — https://github.com/icsdataset/hai

## Setup

**For Linux**
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
**For Windows**
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Running an experiment

Every centralized and federated run is tracked by `src/tracking.py`:

```bash
python -m experiments.conv_ae_centralized --epochs 20
python -m experiments.lstm_ae_centralized --drop-drifting
python -m src.federated.fedavg --split time --clients 5 --rounds 5 --seed 0
```

Each run gets a new folder `experiments/<experiment>/outputs/<run_id>/` (gitignored), with
`run_id` = `YYYYMMDD-HHMMSS_<name>_seed<seed>_<4 hex>`. It holds `config.json` (settings, seed,
command, git commit/branch, package versions), `metrics.csv` (`step, name, value`), `results.json`,
`run.log`, TensorBoard files in `tb/`, and the model weights, scores and tables. A completed run
also writes a small summary to `experiments/registry/<run_id>.json`. Add `--no-register` for quick
checks that should not leave a registry file.

```bash
tensorboard --logdir experiments              # curves of every run (train/loss, val/loss, fed/val_loss, ...)
python -m experiments.summarize               # one table of all registered runs -> experiments/summary.csv
python -m experiments.backfill_tensorboard <old output folder>   # curves for a pre-tracking run
```

**What to commit:** only the registry file (`experiments/registry/<run_id>.json`). Never commit
data, per-second scores, model weights or TensorBoard files (they are gitignored).

**Reproducibility:** a run records the commit it ran on and whether the working tree had
uncommitted changes (`uncommitted_changes` / the `uncommitted` column of the summary). A run with
uncommitted changes cannot be reproduced from its commit; commit first for runs you want to report.

## Status

Design phase — see [`docs/progress.md`](docs/progress.md) for current status and deadlines.
