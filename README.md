# Phase 1: Base Paper Implementation

**Course:** Machine Learning (CS / AI)  
**Instructor:** Mr. Ahmed Raza  
**Department:** AI and DS  
**Group:** 75  
**Group Members:**
- **Hammad Ullah Khan** (Roll No: 24i-2539)
- **Hunain Shahid** (Roll No: 24i-0127)

---

## Selected Research Paper

Reproduction and evaluation of the machine learning system from:

> **Sawant, N. R., Kumar, A., Pant, S., & Kotecha, K. (2026).** *An IoT-driven machine learning system for real-time smart crop recommendation and optimization in precision agriculture.* **Discover Artificial Intelligence**, 6(1), 194. Springer Nature.  
> **DOI:** [10.1007/s44163-026-00896-y](https://doi.org/10.1007/s44163-026-00896-y)  
> **Repository:** [https://github.com/HammadKhan71/ML-Iteration-1](https://github.com/HammadKhan71/ML-Iteration-1)

---

## Results (our implementation vs paper)

| Model | Paper Accuracy | Our Accuracy | Paper F1 | Our F1 (macro) |
|---|---|---|---|---|
| **EGNB** | **99.55%** | **99.55%** | 99.54% | **99.54%** |
| RandomForest | 99.32% | **99.55%** (+0.23) | -- | 99.55% |
| Bagging | 99.09% | 98.86% | 99.09% | 98.86% |
| GradientBoosting | 98.18% | **98.86%** (+0.68) | 98.19% | **98.87%** |
| DecisionTree | -- | 97.95% | -- | 97.94% |

EGNB matches paper exactly (99.55% / 99.55% / 99.54% / 99.54%). RandomForest and GradientBoosting exceed paper values.

---

## Project status

- [x] Paper reviewed (Sawant et al. 2026, DOI 10.1007/s44163-026-00896-y)
- [x] Dataset audited (2200 rows, 22 balanced classes, 7 features, 0 nulls, 0 duplicates)
- [x] Stratified 80/20 split implemented (seed=42, 1760 train / 440 test)
- [x] 5-fold stratified CV on training set only
- [x] All 5 paper models implemented and evaluated
- [x] EGNB: accuracy 99.55%, precision 99.59%, recall 99.55%, F1 99.54%
- [x] Confusion matrices for all 5 models
- [x] One-vs-rest ROC/AUC curves for EGNB (22 classes)
- [x] Paper comparison table, run manifest, feature analysis plots
- [x] CLI inference demo (predict.py)

---

## Paper method

The paper describes 2,200 crop records, seven numerical predictors (N, P, K,
temperature, humidity, pH, rainfall), and a 22-class crop label. It reports a
stratified 80/20 train/test split and five-fold cross-validation. Its proposed
Enhanced Gaussian Naive Bayes (EGNB) = StandardScaler + GaussianNB(var_smoothing=1e-8).
Comparators: Random Forest (100 trees, Gini), Bagging (Decision Tree base),
Decision Tree (Gini), Gradient Boosting.

---

## Repository structure

```text
.
+-- README.md                  # Project overview and run instructions
+-- requirements.txt           # Python dependencies
+-- run_experiment.py          # Main automated pipeline runner
+-- configs/
|   +-- phase1.yaml            # Hyperparameters, random seed (42), and feature list
+-- data/
|   +-- README.md              # Dataset download & verification instructions
|   +-- raw/                   # Raw data location (Crop_recommendation.csv)
|   +-- processed/             # Cleaned / preprocessed cache
+-- src/crop_reproduction/
|   +-- data.py                # Schema validation, checksum audit, data loading
|   +-- models.py              # EGNB, Random Forest, Bagging, Decision Tree, GB definitions
|   +-- experiment.py          # Leak-free split, 5-fold CV, evaluation & plotting
|   +-- predict.py             # CLI inference demonstration tool
+-- outputs/                   # Experiment evaluation outputs (CSV, JSON, metrics)
|   +-- metrics_table.csv
|   +-- paper_comparison.csv
|   +-- data_audit.json
|   +-- split_indices.json
|   +-- run_manifest_latest.json
|   +-- predictions.csv
+-- models/                    # Saved joblib model artifacts
+-- report/                    # Submission documentation
    +-- ML_Phase1_Reproduction_Report_Group75.pdf # Final compiled 13-page report
    +-- report.tex             # Complete LaTeX conference/short report
    +-- PHASE1_SHORT_REPORT.md # Markdown short report
    +-- figures/               # 15 high-res Matplotlib/Seaborn figures & architecture diagrams
```

---

## Setup

Python 3.10 or 3.11 recommended.

```powershell
# Windows
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Dataset

Download `Crop_recommendation.csv` from:
https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset

Place it at `data/raw/Crop_recommendation.csv` **or** the project root.
The file is git-ignored. Run the audit to verify schema before training.

---

## Running the full experiment

```powershell
python run_experiment.py
# or specify paths explicitly:
python run_experiment.py --cfg configs/phase1.yaml --csv data/raw/Crop_recommendation.csv
```

This runs all four steps (audit, CV, test evaluation, output generation) and
writes everything to `outputs/`. Typical runtime: ~90 seconds.

---

## Inference demo

After running the experiment, predict a crop for a sample observation:

```powershell
# Use documented example row
python -m src.crop_reproduction.predict --example

# Provide your own values
python -m src.crop_reproduction.predict --N 90 --P 42 --K 43 --temperature 20.88 --humidity 82.0 --ph 6.50 --rainfall 202.9
```

This is a model inference demo, NOT live IoT integration. All seven features
are required (N, P, K, temperature, humidity, ph, rainfall).

---

## Dependencies

```
numpy>=1.24,<3
pandas>=2.0,<4
scikit-learn>=1.3,<2
matplotlib>=3.7,<4
seaborn>=0.12,<1
PyYAML>=6.0,<7
joblib>=1.3,<2
```

---

## Reproducibility

- All seeds fixed in `configs/phase1.yaml` (random_seed: 42)
- Preprocessing (StandardScaler) fitted inside each CV fold -- no data leakage
- Split indices saved to `outputs/split_indices.json`
- Full run manifest (Python/package versions, params, timestamps) saved to
  `outputs/run_manifest_latest.json`
- Raw predictions saved to `outputs/predictions.csv`
- Paper results and our results are labelled separately in `paper_comparison.csv`

---

## Dataset note

The Kaggle Crop Recommendation Dataset (2200 records, 22 classes, 7 features)
matches the paper description exactly. The paper states data are available from
the corresponding authors on request; this public dataset is a confirmed
structural match and is used as the implementation dataset.

---

## License and attribution

Paper included for research reference under open-access CC BY-NC-ND 4.0.
Dataset: check Kaggle licensing before redistribution.
Source code: see project license file.
