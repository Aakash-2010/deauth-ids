# Evaluation Blueprint: Wi-Fi Deauthentication Detection (Rule-based vs ML)

> **How to use this file.** Give this file to an LLM together with **your own copy** of the
> project: the notebook (`.ipynb`, saved **with its outputs**), any results CSVs/PNGs, and the
> pipeline code if you use it. The LLM then builds the evaluation data sheet from **your**
> version. Section numbers and feature counts below are from one version of the code; yours may
> differ, and the LLM must follow your code, not this file.

---

## Instructions to the LLM

You are extracting evaluation data for a research paper. Follow these rules strictly.

1. **Your sources are only the files you were given.** Every number must come from a cell
   output, a results file (CSV/PNG), or the code itself (for configuration values). Never
   estimate, round up, or fill gaps from general knowledge.
2. **Cite every number.** After each table or value, give its source: notebook section/cell
   heading or the file name (e.g. `results/improvements/loso_summary.csv`).
3. **Missing means missing.** If an item in the template below has no output in the files, write
   `NOT FOUND – <what would be needed>`. Don't drop it silently, and don't compute it yourself
   unless the raw per-row values are present in the files.
4. **The code wins over this blueprint.** If the code differs from what this blueprint expects,
   follow the code and add the item to a **Version differences** list at the end. Examples:
   different models, feature counts, splits, thresholds, or section names.
5. **Check that outputs match the code.** If a cell's saved output doesn't match its current code
   (e.g. it prints a column the code no longer computes, or the code was edited after the run),
   flag it under **Stale outputs**.
6. **Facts, not paper prose.** Produce tables, values, and short factual observations ("rule F1
   falls from X to Y when Z"). Don't write the paper's Evaluation section; the team writes the
   prose.
7. **Copy precision as shown.** Keep the decimals that the output prints (usually 4).

---

## Part A: Implementation (configuration, read from the code)

### A1. Tools and frameworks
- Language and version (notebook metadata `language_info.version`).
- Libraries used: pandas, numpy, scikit-learn, imbalanced-learn, matplotlib, others. Give
  versions if `requirements.txt` or the outputs show them.
- Hardware of the run: CPU thread count (printed by the Part 2 setup cell, e.g.
  `N CPU threads`), RAM if stated.
- If some cells were re-run on a different machine, say which.

### A2. Dataset
- Name and subset (AWID3 Deauthentication; also Disassociation if used).
- Number of session files and which are normal-only vs attack-bearing.
- Rows and attack share for each data scope actually loaded (quick run vs all files), copied
  from the load-cell outputs.
- Columns read from the raw CSVs.

### A3. Features
- List every feature set (e.g. *full* and *behavioral*) with its **exact feature count and
  names**, from the code.
- Which fields were removed as "giveaways" (frame type, subtype, reason code) and why.
- Engineered features and how they're computed (e.g. `seq_delta`, `ia_src`, `src_rate_1s`, RSSI
  handling).
- Whether features are computed per session (no information crossing a train/test boundary).

### A4. Detectors and configuration
| Detector | Type | Key settings (from code) | Tuned on |
|---|---|---|---|
| e.g. Signature rule | rule | subtype ∈ {12, 10} | none |
| e.g. Burst rule | rule | inter-arrival ≤ t, t from grid | training rows, F1 |
| e.g. Multi-condition rule | rule | k-of-3 conditions, thresholds | training rows, F1 |
| e.g. RandomForest | ML | n_estimators, min_samples_leaf, … | |
| e.g. HistGradientBoosting | ML | defaults / random_state | |
| e.g. LogisticRegression | ML | scaler, max_iter | |

Also record the **tuned rule parameters** printed by the code (e.g. `t_ia`, `t_seq`, `t_rate`,
`k` per protocol).

### A5. Class balancing
- Method (SMOTE-NC / class weights / none) and ratio.
- **Which rows it is applied to.** State exactly what the code does (training rows only, or the
  whole dataset). This matters: it affects whether the reported precision and false-alarm rates
  are honest.
- Synthetic rows created (before/after counts, if printed).

---

## Part B: Evaluation metrics (definitions)

Define each KPI that the code actually reports, as computed by the code:

| Metric | Definition (from the code) | Why it matters here |
|---|---|---|
| Precision | TP / (TP + FP) | |
| Recall (detection rate) | TP / (TP + FN) | |
| F1 | harmonic mean of precision and recall | primary metric; data is imbalanced |
| FAR (false-alarm rate) | FP / (FP + TN) | operational cost of false alerts |
| PR-AUC / ROC-AUC | from model scores (ML only) | threshold-free ranking quality |
| TP / FP / FN / TN | confusion matrix counts | |
| Throughput | frames scored per second | note what is and isn't timed |
| Training / tuning time | seconds | |
| Detection latency | first attack frame → first alert | from the mitigation simulation |
| Frames leaked | attack frames before first alert | |
| False blocks | legitimate sources that would be blocked | |
| Model size, memory, energy | if measured | otherwise `NOT FOUND` |

State the decision threshold used (e.g. probability > 0.5) and any other thresholds.

---

## Part C: Experimental setup

- **Protocols:** describe each split exactly as coded, e.g. Protocol A = random stratified
  70/30; Protocol B = train on sessions X–Y, test on unseen sessions Z. Include the validation
  split if there is one, and what it's used for.
- **Repetition / robustness:** number of leave-one-session-out folds, number of seeds, any
  repeated runs. State plainly whether **formal significance tests** (e.g. Wilcoxon, t-test,
  confidence intervals) were run; if not, write `NOT FOUND – no significance test in code`.
- **Random seed(s)** used.
- **Train/test sizes and attack shares** per protocol (copied from outputs).

---

## Part D: Results tables (one per experiment found)

For each experiment below that exists in the code, reproduce the printed table **in full**, with
precision, recall, F1 and FAR for every detector. Use this layout:

| Protocol | Feature set | Detector | Precision | Recall | F1 | FAR |
|---|---|---|---|---|---|---|

Experiments to look for (names may differ in your version):

1. **Baseline comparison:** rule vs ML, full vs behavioral features, Protocol A and B.
2. **Improved comparison:** with validation split and the multi-condition rule.
3. **Feature importance:** top 10 features per feature set (impurity and/or permutation).
4. **Leakage check:** F1 when fingerprint fields (frame length, duration, data rate) are removed,
   alone and together, plus the change in F1.
5. **Seed check:** per-seed F1 and mean ± std for any result tested across seeds.
6. **Novel attack:** trained on deauthentication, tested on disassociation.
7. **Balancing ablation:** SMOTE-NC vs class weights vs none.
8. **Speed:** throughput and training/tuning time per detector.
9. **Operating points:** recall and realised FAR at fixed false-alarm budgets (e.g. 1%, 0.1%),
   with thresholds chosen on validation.
10. **Leave-one-session-out:** mean, std, min, max F1 and mean FAR per detector, number of folds.
11. **Full-dataset run:** all session files, both protocols.
12. **Mitigation simulation:** session replayed, feature set used, latency, frames leaked,
    exposure with and without response, false blocks, top block-list candidates. Note whether
    broadcast/multicast addresses are excluded.
13. **Pipeline (`main.py`) results**, if present: report them separately and note which dataset
    they come from. If it's the synthetic sample, mark them **not for the paper**.

---

## Part E: Comparative evaluation

Using only the tables above, build:

1. **Baseline vs ML summary:** for each protocol × feature set, the best rule and the best ML
   model with their F1 and FAR side by side, and the gap.
2. **Same-session vs cross-session:** for each detector, F1 in Protocol A vs Protocol B (and
   leave-one-session-out mean), and the change.
3. **Known vs novel attack:** for each detector, F1 on the deauth test vs the disassociation test.
4. **State of the art:** write `PLACEHOLDER – team to add published results with citations`.
   Don't supply literature numbers.

---

## Part F: Sensitivity analysis

From the existing outputs, list how results change with:
- the balancing method,
- the false-alarm budget / decision threshold,
- the removal of each fingerprint field group,
- the random seed,
- the amount of data (quick run vs all files),
- the rule thresholds (if a sweep is printed).

---

## Part G: Data visualisation map

List every figure the code saves (file name and the cell that creates it). For each, say what it
shows and which part above it supports (e.g. `f1_comparison.png` → Part E1). Note any figure
whose numbers no longer match the tables (e.g. a diagram showing outdated feature counts).

---

## Part H: Observations for discussion (factual)

List short factual statements, each backed by numbers and a source. Cover at least:
- where the rule-based detector holds up and where it collapses (and on which features);
- whether ML performance survives cross-session testing, fingerprint removal, and novel attacks;
- any **unexpected or non-monotonic result** (e.g. a score that drops when one field group is
  removed but not when more are removed). Include what the seed check shows;
- any detector whose recall drops sharply at a strict false-alarm budget;
- differences between the quick run and the full-dataset run.

---

## Part I: Caveats and gaps (must be included)

- What the speed numbers exclude (e.g. frame parsing and feature extraction).
- Which results came from a different machine or code version.
- Any experiment that couldn't run (missing data folder, etc.).
- Metrics requested by the paper guidelines but not measured (memory usage, energy efficiency,
  significance tests, state-of-the-art comparison).
- **Version differences** (rule 4) and **Stale outputs** (rule 5).

---

## Output format

Return one Markdown document with headings Part A to Part I, in that order, with tables wherever
there are numbers and a source line under each table.
