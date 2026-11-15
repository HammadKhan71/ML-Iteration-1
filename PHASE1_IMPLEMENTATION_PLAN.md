# Phase 1 implementation plan: IoT crop recommendation paper

## Objective and scope

Reproduce the **machine learning core** of Sawant et al., *An IoT-driven machine learning system for real-time smart crop recommendation and optimization in precision agriculture* (2026), DOI: https://doi.org/10.1007/s44163-026-00896-y. Train and evaluate the crop classifiers on a documented, reproducible dataset and compare our measured results with the paper. A physical Arduino/ESP32/Blynk system is outside the initial Phase 1 build. A small local inference example can demonstrate how a complete seven-feature reading would be submitted to the trained model, but it must be labelled a simulation.

The assignment requires a short report, complete source code, README with exact run instructions and dependencies, dataset access instructions, reproducible experiments, and representative outputs. The report must keep the authors' results distinct from our own.

## What the paper actually specifies

| Item | Published description | Implementation decision |
| --- | --- | --- |
| Task | Predict one of 22 crop labels from soil and climate conditions | Multiclass classification, not yield or fertilizer optimization |
| Dataset | 2,200 records; N, P, K, temperature, humidity, pH, rainfall, and label | Seven numerical predictors plus one target column; inspect the chosen file before assuming it is identical |
| Split | Stratified 80% training / 20% test | 1,760 training and 440 test rows if using all 2,200 records; record seed and class counts |
| Cross validation | Five folds during model building | Stratified five-fold CV **within training only**; report mean and standard deviation separately from held-out test scores |
| Enhanced Gaussian Naive Bayes (EGNB) | `StandardScaler` followed by `GaussianNB(var_smoothing=1e-8)` | Implement as a scikit-learn `Pipeline`, fitting the scaler inside each CV fold |
| Comparators | Random Forest, Bagging with decision trees, Decision Tree, Gradient Boosting | Implement all four with logged parameters and the same split; RF has 100 trees and Gini impurity explicitly stated |
| Metrics | Accuracy, precision, recall, F1, confusion matrix, one-vs-rest ROC/AUC | Report macro and weighted multiclass averages clearly; do not assume the paper's averaging convention |
| Authors' published results | EGNB accuracy 99.55%, precision 99.56%, recall 99.55%, F1 99.54%; RF accuracy 99.32%; Bagging accuracy 99.09%; Gradient Boosting accuracy 98.18%, F1 98.19% | Treat these as reference values only. Decision Tree and some comparator metrics are not clearly stated in text; do not invent them. |

**Paper ambiguities:** The article does not provide a downloadable exact dataset or complete source code; its data-availability statement says data are available from corresponding authors on reasonable request. The exact split seed and several hyperparameters are not specified. It calls the table “8 features” although the named inputs are seven plus the crop label. It discusses live soil moisture and soil temperature, but moisture is not an ML input, and the listed hardware does not clearly provide all seven required inputs. It also describes synthetic NPK values. Therefore, a tabular benchmark reproduction cannot establish field performance or a working live sensor-to-model system.

## Dataset acquisition and provenance gate

1. Look for an exact author-provided dataset or code. If unavailable, use the public [Kaggle Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) as a **candidate alternative**, not as a verified copy of the authors' training data. Record the dataset page, uploader, download date, file name, file hash, and license/redistribution terms.
2. Validate shape, column names/order, numeric types, label count and frequencies, nulls, duplicates, ranges, and suspicious or impossible values. Save a machine-readable audit. Compare its published summary ranges with the article's reported ranges before claiming similarity.
3. Keep the raw file unchanged. Do not synthesize NPK values or silently replace data unless the authors' actual transformation is known. If the candidate dataset differs, document the difference prominently and call the experiment a closest valid implementation.
4. Place the downloaded file under `data/raw/` locally; use README download instructions or a script for redistributable data. Avoid committing a restricted or unnecessarily large file.

## Implementation work packages

### 1. Repository setup and data audit

- Create a Python project with `requirements.txt`, `.gitignore`, README, configuration, and scripts under `src/`.
- Add one command to validate the dataset and produce `outputs/data_audit.json` and a class-distribution figure.
- Fix feature order as `N, P, K, temperature, humidity, ph, rainfall`; validate it at both training and inference time.

**Done when:** a fresh checkout can install dependencies, place/download the dataset as documented, and run the audit with the expected schema.

### 2. Reproduce the model protocol

- Split once with `train_test_split(..., test_size=0.20, stratify=y, random_state=<recorded seed>)`. Save train/test row identifiers or their hashes.
- Keep the 20% test partition untouched until model settings are fixed. Use `StratifiedKFold(n_splits=5, shuffle=True, random_state=<same documented seed>)` on the training portion.
- EGNB: `Pipeline([StandardScaler(), GaussianNB(var_smoothing=1e-8)])`.
- Plain GNB diagnostic: `GaussianNB()` on raw features. Compare it to scaled GNB with default smoothing and EGNB with `1e-8`, as a clearly labelled check of the article's claimed enhancement.
- Comparators: `RandomForestClassifier(n_estimators=100, criterion='gini', random_state=...)`; `BaggingClassifier(estimator=DecisionTreeClassifier(random_state=...), random_state=...)`; `DecisionTreeClassifier(criterion='gini', random_state=...)`; `GradientBoostingClassifier(random_state=...)`. Use library defaults for settings the paper omits and record the actual resolved parameters and package versions. Do not imply those defaults are the authors' settings. If pruning or boosting settings cannot be recovered, make any additional tuning a separate experiment.
- Put all preprocessing inside pipelines to prevent cross-validation leakage. Do not select the final model by test accuracy.

**Done when:** the same input, configuration, and seed regenerate identical splits, CV tables, and test predictions in the same software environment.

### 3. Evaluate and compare

- For every model, save five-fold training CV mean/std and held-out test accuracy, macro precision/recall/F1, and weighted precision/recall/F1. Specify `zero_division` handling.
- Produce a labelled 22-class confusion matrix and per-class classification report for EGNB. Compute one-vs-rest AUC from **probabilities** if every class has positive and negative test examples; disclose any undefined classes. Do not round per-class AUC to 1.00 before interpretation.
- Create `outputs/paper_comparison.csv` with paper value, our value, difference in percentage points, and a comparability note for each reported metric. State dataset, seed, averaging, and hyperparameter uncertainty beside the comparison.
- Save raw predictions/true labels so every report number can be traced to a run. Capture configuration, Python and package versions, runtime environment, and execution date in a run manifest.
- Inspect error cases and test whether an apparently high score is specific to this curated dataset. No claim about field accuracy, yield gain, or real-time latency without a corresponding experiment.

**Done when:** tables and figures are generated by code from saved outputs, with no manually fabricated numbers.

### 4. Optional local inference demonstration

After model evaluation, expose a small CLI that accepts **all seven** required values, validates their names/units/ranges, loads the fitted pipeline, and prints a crop label (optionally class probabilities). Use a row from the test file only as a documented example. This demonstrates model invocation, not live IoT integration. Soil moisture alone cannot substitute for humidity or rainfall, and soil temperature may not match the dataset's temperature definition.

### 5. Short report and submission package

Suggested report sections, following the project brief:

1. Cover page: project title, paper title/DOI, course, group number, names and roll numbers, submission date.
2. Introduction and research objective.
3. Paper methodology and system workflow, distinguishing the ML experiment from the proposed IoT hardware.
4. Dataset source, schema, audit, and any difference from the authors' data.
5. Preprocessing, stratified split, five-fold CV, models, settings, libraries and computer environment.
6. Our results: metric table, confusion matrix, selected per-class results and ROC/AUC if useful.
7. Paper-versus-ours comparison and reasons for differences, with comparable and non-comparable results marked.
8. Limitations, implementation challenges, conclusion, and Phase 2 possibilities (briefly, without claiming a contribution yet).
9. References for the paper, dataset, software and any reused code.

README: overview; exact dataset source/access steps; Python version; installation; single-command audit/train/evaluate/report generation; fixed seeds; expected output paths; example inference; known limitations. Include only actual generated figures and tables. Verify commands on a clean environment before submission.

## Proposed repository layout

```text
README.md
requirements.txt
PHASE1_IMPLEMENTATION_PLAN.md
data/README.md
data/raw/                  # downloaded dataset, if license permits local use
src/crop_reproduction/
  data.py                  # schema, audit, load
  models.py                # paper-inspired model definitions
  experiment.py            # split, CV, fit, evaluate, save outputs
  predict.py               # optional seven-feature CLI
configs/phase1.yaml        # seed and all explicit settings
outputs/                   # generated metrics, manifest, figures
report/                    # short report source and final submission
```

## Sequence and checkpoints

| Checkpoint | Estimated focused work | Evidence |
| --- | --- | --- |
| Paper extraction and dataset provenance | 0.5–1 day | Method/specification notes and dataset audit |
| Pipeline and model comparisons | 1–2 days | Reproducible run, CV and held-out results |
| Error analysis and paper comparison | 0.5–1 day | Figures and comparison table |
| README, short report, clean-run check | 1 day | Final code package and report |

These are planning estimates, not a deadline. The exact data source and grading deadline remain unknown. The first implementation gate is to verify the dataset before training.

## Sources

- Assignment brief supplied by the user: `C:/Users/surface/Downloads/ML_Project_Description (1).pdf`.
- Sawant et al. (2026): https://doi.org/10.1007/s44163-026-00896-y.
- Candidate alternative dataset: https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset. Its identity with the authors' dataset is unverified.
