# Wi-Fi Deauthentication Attack Detection Using Machine Learning

A head-to-head comparison of a **rule-based** detector and **ML** detectors (Random Forest,
Gradient Boosting, MLP) for 802.11 deauthentication attacks. Every detector reads the **same
feature matrix**, built by the same code, so any difference in performance comes from the
detection method alone. A mitigation module responds when an attack is detected.

Stack: Python 3, pandas, numpy, scikit-learn, imbalanced-learn (SMOTE-NC only), joblib, matplotlib,
PyYAML (and scapy for the live stub only).

The repo has two parts:

- **The pipeline** (`main.py` and the packages below) is the modular system: shared features,
  detectors, mitigation responder, CLI, tests.
- **The notebook** (`AWID3_Deauth_RuleVsML.ipynb`) holds the research experiments. It has its
  own, larger feature set and is where the reported results come from. See [Notebook](#notebook).

## Setup

```bash
cd deauth-ids
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start (synthetic sample, no download needed)

Generate the synthetic sample first. It isn't stored in the repo. Then set `dataset: sample` in
`config.yaml`.

```bash
python data/generator.py   # writes data/sample/sample_frames.csv (~2000 frames, ~14% deauth)
python main.py train       # fit + save the ML detectors to models/; report on validation
python main.py evaluate    # compare all detectors on the test split; writes outputs/
python -m pytest -q        # smoke test
```

Use `--seed N` to generate a different sample. The smoke test generates its own data.

> The synthetic sample only shows that the pipeline works. **Don't report its numbers** in the
> paper; use AWID3 for that.

## Getting AWID3

1. Request access to AWID3 through the AWID project page at the University of the Aegean
   (icsdweb.aegean.gr/awid). Download the **CSV** edition.
2. Copy the CSVs for the **Deauth** attack into `data/awid3/`. This can be one file or a
   folder of files; files are read in numeric filename order (`Deauth_2` before `Deauth_10`).
   The folder is git-ignored.
3. In `config.yaml`, set `dataset: awid3`.
4. Run `python main.py train`. The loader prints every column it finds and warns about any
   canonical field it can't match. If a column name differs in your copy, add it to the
   candidate list under `columns:`. The first candidate found in the file is used.
5. For a quick development run on the large files, set `loader.max_rows_per_file` (for example
   `200000`). This keeps the first N rows of each file instead of sampling rows at random,
   because random sampling would break the time windows the features depend on.

## Data partitioning

```
data/awid3/Deauth_0 .. Deauth_30   ->  train 70% | validation 15% | test 15%
data/awid3/Deauth_31, Deauth_32    ->  holdout (never read by train or evaluate)
```

- **Holdout.** The last `loader.holdout_files` files (default 2) are never read by `train`
  or `evaluate`, so the models never see them, not even for tuning. Only `python main.py holdout`
  reads them. This needs a folder with more files than that, so the single-file sample has no
  holdout.
- **Validation** is where you tune rule thresholds and model hyperparameters. `train` prints
  every detector's scores on it.
- **Test** is what `evaluate` reports. Tune on validation, report on test and holdout.
- With `shuffle_split: true` (the default) the three splits are stratified random splits. With
  `false` they follow time order. That doesn't work for AWID3 Deauth: the attacks only start in
  file 21, so a time-ordered 70% training cut contains no attacks (the loader stops with an error).
  The holdout files are later in time and never seen, so they serve as the time-ordered test.

Only the `Normal` and `Deauth` rows are kept, and the label becomes binary (0 = normal,
1 = deauth). To also count disassociation floods as attacks, add `Disas` to `labels.attack`.

## CLI

| Command | What it does |
|---|---|
| `python main.py train` | load (non-holdout files) → extract features → split → train and save RF, GB and MLP → scores on **validation** |
| `python main.py evaluate` | same split (same seed) → rule-based plus saved ML detectors → scores on **test**, plots, responder |
| `python main.py holdout` | load **only** the holdout files → extract → scores on **holdout**, plots, responder |
| `python main.py run-live --iface wlan0mon` | live-capture **stub**. Needs scapy, root and a monitor-mode NIC |

All commands accept `--config path.yaml`.

Outputs, in `outputs/`:

- `<stage>_comparison.csv`, where `<stage>` is `validation`, `test` or `holdout`: accuracy,
  precision, recall, F1, TN/FP/FN/TP, latency (ms per sample) and model size (KB)
- `<stage>_scores_bar.png` and `<stage>_latency_vs_f1.png`
- `alerts.jsonl` and `blocklist.txt`, written by the responder

The data is imbalanced, so **F1 and the confusion matrix are the primary metrics**.

## Shared features (`features/extract.py`)

| Feature | Meaning |
|---|---|
| `is_mgmt_deauth`, `is_mgmt_disassoc` | frame subtype is 12 (deauth) or 10 (disassoc) |
| `deauth_rate_window` | deauth and disassoc frames in the trailing `features.window_seconds` |
| `seq_delta` | gap from the expected next sequence number for the same transmitter (mod 4096) |
| `inter_arrival_time` | seconds since the previous frame |
| `rssi`, `rssi_deviation` | signal strength, and how far it is from that transmitter's rolling mean |
| `reason_code` | deauth/disassoc reason code (0 for other frames) |

Features are computed on the full time-ordered stream **before** the train/validation/test split, and they
only look backward in time. This means the same code also works online in the live stub.

## Module → system-diagram block

| Diagram block | Module |
|---|---|
| Data acquisition | `data/loader.py` (AWID3 / sample), `data/generator.py` (synthetic), `live/sniff_stub.py` (live) |
| Feature extraction (shared) | `features/extract.py` |
| Detection: common interface | `detectors/base.py` |
| Detection: rule-based | `detectors/rule_based.py` |
| Detection: ML | `detectors/ml.py` |
| Mitigation / response | `mitigation/responder.py` |
| Evaluation | `evaluate/metrics.py` |
| Orchestration / CLI | `main.py`, configured by `config.yaml` |

## Notebook

`AWID3_Deauth_RuleVsML.ipynb` compares the rule-based and ML detectors (Random Forest,
HistGradientBoosting, Logistic Regression) on AWID3. It is self-contained and doesn't import the
pipeline packages.

- **Two feature sets.** *Full* includes frame type, subtype and reason code, which make deauth
  trivially detectable. *Behavioral* drops those three, so detectors must rely on timing, sequence
  numbers, RSSI and rate.
- **Two protocols.** A is a random 70/30 split. B trains on sessions 21–29 and tests on unseen
  sessions 30–32.
- **Part 1** (sections 1–12): baseline comparison, feature importance, mitigation simulation.
- **Part 2** (sections 2.1–2.10): corrected RSSI, a multi-condition rule, leakage check (with a
  seed check in 2.3b), deauth-to-disassociation test, balancing ablation, speed, fixed
  false-alarm operating points, leave-one-session-out, and a full 33-file run. Part 2 runs on its
  own and takes about an hour on a 16-thread machine.

SMOTE-NC is applied to the **training rows only**; validation and test keep the real attack rate.

**Data.** Put `deauth.zip` (the AWID3 Deauth CSVs) next to the notebook or in `data/awid3/`.
Section 2.4 also needs the Disassociation CSVs (`Disas_28.csv` .. `Disas_40.csv`) in
`disas_data/`. Outputs go to `results/` and `results/improvements/`. The data and outputs are
git-ignored.

**Packages.** `requirements.txt` plus Jupyter (`pip install notebook`).
