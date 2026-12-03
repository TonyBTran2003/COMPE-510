# COMPE 510 — Network Intrusion Detection

Performance-improvement revision of the four-model COMPE 510 project. We classify each five-second interval of CICIDS2017 network traffic as normal (0) or attack (1), using packet-header statistics. The original proposal PDF and inherited attack schedule are included. The original 16 input columns are unchanged. This revision compares more settings, class weights, ratios, log transforms and compact causal history without PCA or extra algorithms.

## Quick start for the existing project (recommended)

Keep your original GitHub main branch and original `results/` folder. Extract this source archive into a separate folder or onto a new experimental branch. If using a separate folder, copy your existing `data/intervals.csv` and `data/capture_manifest.json` into its `data/` folder; optionally copy the previous `results/` folder as `results/` to compare. The raw captures and large packet CSV are not needed. Create/activate a virtual environment and install the existing dependencies (see Setup below).

```bash
python -m unittest discover -s tests -v
python run_project.py --reuse-processed --results-dir results_improved
python compare_runs.py --baseline-dir results --improved-dir results_improved  # only if old results exist
streamlit run app.py -- --results-dir results_improved
```

The improved run preserves `results/` when you specify `results_improved`. Compare validation AP, accuracy, precision, recall, F1 and false-positive rate; do not choose settings after inspecting Friday results. The old Friday test split was previously examined, so the comparison is exploratory, not independent confirmation. A fresh unseen capture is required for independent verification.

### What changed

- Six explicit raw-feature configurations per algorithm, including the previous two as controls. Feature modes and then class weights are tested at the best prior settings; this is a staged search, not an exhaustive grid.
- Raw (16), ratios (24), temporal (72: current + ratios + 48 trailing means); logistic regression also tests log1p versions of ratios and temporal features. The raw CSV never needs to change. Ratios use safe zero-denominator handling.
- Temporal means use only prior contiguous five-second rows for the preceding 30, 60 and 300 seconds. They reset at gaps/day/split boundaries. At a new segment, missing history is zero, and partially populated histories average available prior rows. No timestamps or labels enter the model as predictors.
- Class weighting: unweighted, square-root balanced, and balanced positive-class multipliers derived solely from training prevalence. Logistic regression uses weighted cross-entropy gradients; handwritten Random Forest uses weighted bootstrap sampling; AdaBoost and XGBoost receive sample weights through their libraries.
- Highest Thursday validation AP selects the model configuration and application algorithm. Default decision threshold maximizes validation F0.5 (precision emphasis) subject to validation recall >= 0.50. Alternative F1 and accuracy objectives are available. A higher threshold may improve accuracy and reduce false positives at the cost of recall; threshold changes alone cannot improve AP. Validation recall constraints do not guarantee test recall.
- If a temporal model is selected, keep the best separately evaluated non-temporal model of the same algorithm for manual/timestamp-free input. The app labels the active mode and its threshold. Captured examples use their actual preceding Friday intervals; CSV uploads with timestamps start history at the first uploaded row. Fallback metrics are exported separately.

For an accuracy-focused run, set the criterion before evaluating Friday:

```bash
python run_project.py --reuse-processed --results-dir results_accuracy --threshold-policy accuracy --min-recall 0.5
```

To reproduce the original two-candidate search and F1 threshold in a separate folder:

```bash
python run_project.py --reuse-processed --results-dir results_original --search original --threshold-policy f1 --min-recall 0
```

The expanded search may be slower, especially the handwritten forest. No real performance improvement is guaranteed; do not use synthetic unit-test results in the report.

## 1. Setup (WSL / Linux / macOS)

Open this folder in VS Code, then open a terminal in the folder containing `run_project.py`.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

Without uv, use `python3 -m venv .venv`, activate it, and run `python -m pip install -r requirements.txt`. For Windows PowerShell, use `.\.venv\Scripts\Activate.ps1` after creating a Windows virtual environment. Python 3.12 is the recommended version; the dependency ranges are intentionally not pinned to unverified future package versions.

Place these raw captures in `pcap/` (case-insensitive matching):

```text
Monday-WorkingHours.pcap
Tuesday-WorkingHours.pcap
Wednesday-workingHours.pcap
Thursday-WorkingHours.pcap
Friday-WorkingHours.pcap
```

Dataset source: Canadian Institute for Cybersecurity, University of New Brunswick, CICIDS2017, https://www.unb.ca/cic/datasets/ids-2017.html. The supplied raw dataset is not included in this ZIP. The original proposal estimates about 50 GiB; actual sizes and counts are measured by the code. Keep ample free disk space for the intermediate packet CSV and raw captures. PCAP extraction processes all five full files and can be slow. It reads sequentially rather than loading the entire dataset into RAM. No live capture is performed.

### Quick code verification (no PCAPs necessary)

```bash
python -m unittest discover -s tests -v
```

Unit tests use small temporary fixtures and do not change the research datasets or results.

### Real experiment — run everything

```bash
python run_project.py
```

### Real experiment — run each step separately (recommended)

| Command | What it does | Main output |
|---|---|---|
| `python packet_processing.py` | Read all five PCAP files and extract packet headers into one table | `data/packets.csv`, `data/capture_manifest.json` |
| `python preprocessing.py` | Summarize packets into 5-second windows, label and split | `data/intervals.csv` |
| `python explore.py` | Dataset sizes, class counts, feature statistics, correlations and plots | `results/eda/` |
| `python train.py --model logistic` | Train logistic regression by hand | `results/models/logistic.joblib` |
| `python train.py --model forest` | Train random forest by hand | `results/models/forest.joblib` |
| `python train.py --model ada` | Train AdaBoost using scikit-learn | `results/models/ada.joblib` |
| `python train.py --model xgb` | Train XGBoost using its library | `results/models/xgb.joblib` |
| `python evaluate.py` | Compare all four saved models and select the app model based on validation AP | `results/comparison/` |
| `streamlit run app.py` | Start the interactive web app; open the Local URL shown in the terminal | Browser interface |
| `python -m unittest discover -s tests -v` | Run unit tests | Terminal pass/fail |

Use Ctrl+C to stop Streamlit. After preprocessing, `python train.py` trains all four models together. Rerunning a model invalidates the old comparison summary; rerun `python evaluate.py` before using the app.

To avoid repeating packet extraction:

```bash
python run_project.py --skip-packets       # use data/packets.csv, rebuild features
python run_project.py --reuse-processed   # use data/intervals.csv, rebuild EDA/models/results
```

If you generated `Problem_and_Data/Packet_Processing/data/packets.csv` from the old code, you can copy it to the new `data/packets.csv` (it contains all required columns). Run `python run_project.py --skip-packets`. The old CSV must contain all five days in chronological order. No manifest is generated when reusing an old file, so EDA will mark raw size/compression as unknown; measure the original raw files separately or regenerate them through this version. Do **not** reuse the old PCA/temporal NPZ or old model results.

If the preprocessor reports out-of-order windows, it has stopped rather than silently mislabel data. In WSL/Linux, if needed, sort the CSV using the following command (requires extra disk space); the timestamp is the first column of this revised packet CSV:

```bash
# ONLY for this revised CSV with timestamp in column 1; old CSV has timestamp in column 2.
{ head -n 1 data/packets.csv; tail -n +2 data/packets.csv | LC_ALL=C sort -t, -k1,1n; } > data/packets_sorted.csv
mv data/packets_sorted.csv data/packets.csv
python preprocessing.py
```

## 2. Dataset and problem formulation

Given packet timestamps and header fields, build a vector x(t) of 16 nonnegative features for window [t,t+5 seconds). Predict y(t) in {0,1}. Label 1 means the window overlaps one or more intervals in the original team's `attack_schedule.csv`, not that each packet is malicious. UTC Unix timestamps are used. Confirm the inherited attack schedule against the dataset documentation before claiming ground-truth accuracy; the revision does not independently validate that schedule. Empty internal windows become zero features; overnight gaps are not fabricated. No timestamps, dates, labels, IP addresses or ports themselves are given to the classifier. Port/IP counts are used instead.

All models start from the same 16 feature columns. The staged validation search can select additional derived ratios and past-window averages; PCA is not used.

| Feature(s) | Meaning |
|---|---|
| `packet_count`, `total_bytes` | Total packets and wire bytes |
| `mean_packet_size`, `std_packet_size`, `min_packet_size`, `max_packet_size` | Packet length statistics (bytes, population SD) |
| `tcp_count`, `udp_count`, `other_count` | Counts by transport protocol |
| `unique_src_ips`, `unique_dst_ips` | Number of distinct nonmissing source and destination IP addresses |
| `unique_src_ports`, `unique_dst_ports` | Number of distinct nonmissing source and destination ports |
| `syn_count`, `ack_count`, `rst_count` | TCP flag counts; flags can overlap |

Fixed chronological split: Monday–Wednesday July 3–5, 2017 for training; Thursday July 6 for validation; Friday July 7 for final testing. There must be both labels in each split. Training, scaling, model fitting and tuning must not use Friday labels. EDA produces descriptive whole-dataset statistics for the report; use training statistics (not Friday) to design features. The original team previously inspected this capture week, so the Friday split is not a wholly independent external validation.

Goals from the proposal: process at least 10% of the raw dataset, final processed dataset at most 10% of raw bytes, test AP above the no-skill reference (attack prevalence), and stretch goal AP >= 0.80. The pipeline processes all five supplied captures and reports byte sizes and comparison metrics. The AP goal is not guaranteed.

## 3. Four classifiers

| Model | Implementation | Main logic |
|---|---|---|
| Logistic Regression | From scratch, NumPy only | Train-only standardization, sigmoid, weighted binary cross-entropy gradients, gradient descent, L2 penalty |
| Random Forest | From scratch, NumPy only | Optional class-weighted bootstrap samples, random feature subsets, custom decision trees, Gini impurity, average leaf probabilities |
| AdaBoost | scikit-learn | Boost shallow trees; focus on misclassified training examples |
| XGBoost | XGBoost library | Sequential trees optimize a regularized boosting objective |

See `models/` for the algorithms. The two from-scratch models do not call sklearn estimators, library trees, or library optimization routines. Scikit-learn is still used for metrics and the library-based AdaBoost method. Each algorithm gets six raw-feature candidate configurations, then feature-mode and weighting trials. Pick the highest Thursday validation AP, breaking ties in candidate order. Tune the classification threshold with the preselected validation objective and recall constraint, then apply it unchanged to Friday. The app model is chosen by validation AP, not by Friday performance.

`results/models/<model>.json` records full selected hyperparameters, feature mode, class weighting, validation metrics, threshold policy and training times. `<model>_trials.csv` contains all candidate results. All classifier artifacts are generated locally; never load untrusted joblib files.

## 4. Evaluation and application

- `results/eda/dataset_summary.json`: raw/processed sizes, packet counts, interval counts, compression goal.
- `results/eda/environment.json`: Python, OS and dependency versions.
- `results/eda/daily_summary.csv`, `feature_statistics.csv`, `train_feature_statistics.csv`, `train_feature_means_by_label.csv`: dataset statistics.
- `results/eda/class_distribution.png`, `correlation.png`, `traffic_over_time.png`: EDA figures.
- `results/comparison/metrics.csv`: AP, accuracy, precision, recall, F1, false-positive rate, and confusion counts for every model/split.
- `results/comparison/precision_recall_validation.png`, `precision_recall_test.png`, `test_comparison.png`, `<model>_confusion_matrix.png`: figures for your report and presentation.
- `results/comparison/summary.json`: selected app model, baseline AP, test AP, and goal status.
- `results/comparison/<model>_<split>_predictions.csv`: interval-level results.

Application: choose an existing captured Friday interval, upload a CSV with the 16 feature columns, or manually type the statistics. Click Predict to get normal/attack labels, attack scores, threshold, counts and (for multiple intervals) a score plot. You can download an example input CSV and prediction CSV. Optional `window_start` provides chronological context when a historical model wins; `date` and `split`, if present, also reset history. Labels are never used as predictors. Without timestamps, use the static fallback if needed. It is intentionally a processed-data application, not a live packet capture or raw PCAP upload tool. Attack scores are not necessarily calibrated probabilities. The app rejects synthetic model bundles and missing/invalid numeric inputs.

## 5. What each source file does

```text
config.py                    Shared features, capture names and paths
packet_processing.py         Raw PCAP -> packet CSV
preprocessing.py             Packet CSV -> labeled interval CSV
data_utils.py                Read data, select features and splits
feature_engineering.py        Ratios, logarithms and causal history
compare_runs.py               Before/after metrics (same dataset only)
explore.py                   Exploratory data analysis
models/logistic_regression.py Handwritten logistic regression
models/random_forest.py       Handwritten trees and random forest
models/adaboost.py            Library AdaBoost
models/xgboost_model.py       Library XGBoost
train.py                     Fit and tune models, save model bundles
evaluate.py                  Compare models, generate metrics and plots
predict.py                   Load selected model and predict new feature rows
app.py                       Streamlit interface
run_project.py               Run the stages in order
tests/test_pipeline.py       Original unit tests
tests/test_improvements.py   New feature, weighting and threshold tests
Related_Work/                Literature draft and original bibliography
Report/                      Report checklist (not the completed final report)
Video_Demonstration/         Recording guide
Proposal_Presentation.pdf    Original submitted proposal slides
```

## 6. Submission status

This is a code revision, not a finished research submission. Run with actual PCAP files, inspect and interpret the new experimental outputs, verify source references, and write your 5–7 page report with a truthful contribution section and video link. Prepare the updated 7–10 slide, 7–8 minute final presentation and record the 1–3 minute demonstration. See `Report/README.md` and `Video_Demonstration/README.md`. Do not present synthetic results or the older pipeline's documented scores as new results. Raw PCAPs and the large intermediate packet CSV are gitignored. Review the processed dataset, results and course permissions before publishing; arrange raw dataset delivery per instructor instructions. The source archive excludes generated data/results and the final presentation (which contains old experimental numbers).
