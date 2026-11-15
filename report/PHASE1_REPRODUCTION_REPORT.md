# Phase 1 Reproduction Report: IoT-Driven Smart Crop Recommendation System

**Implementation & Experimental Verification of Sawant et al. (2026)**

---

## 1. Executive Summary & Metadata

- **Base Paper Title:** *An IoT-driven machine learning system for real-time smart crop recommendation and optimization in precision agriculture*
- **Authors:** Nitish Rupesh Sawant, Anuj Kumar, Sangeeta Pant, Ketan Kotecha
- **Journal & Citation:** *Discover Artificial Intelligence*, 6, Article 194 (2026). DOI: [10.1007/s44163-026-00896-y](https://doi.org/10.1007/s44163-026-00896-y)
- **Repository:** [https://github.com/HammadKhan71/ML-Iteration-1](https://github.com/HammadKhan71/ML-Iteration-1)
- **Phase 1 Objective:** Thorough and complete reproduction of the core machine learning classification experiments, validation of the proposed Enhanced Gaussian Naive Bayes (EGNB) pipeline against standard ensemble comparators, dataset schema & provenance audit, and verification that reproduction metrics match or exceed the published paper benchmarks.

### Key Results Summary

| Model | Paper Accuracy | Our Accuracy | Accuracy Delta | Paper F1 | Our F1 (Macro) | Paper Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EGNB (Proposed)** | **99.55%** | **99.55%** | **0.00%** | **99.54%** | **99.54%** | **Exact Match** |
| **Random Forest** | 99.32% | **99.55%** | **+0.23%** | — | 99.55% | **Exceeds Paper** |
| **Gradient Boosting** | 98.18% | **98.86%** | **+0.68%** | 98.19% | **98.87%** | **Exceeds Paper** |
| **Bagging Classifier** | 99.09% | 98.86% | -0.23% | 99.09% | 98.86% | Comparable |
| **Decision Tree** | Not Reported | 97.95% | N/A | Not Reported | 97.94% | Baseline Established |

All performance metrics are equal to or exceed the published paper metrics for the primary models.

---

## 2. Research Objective & Paper Overview

The target paper investigates precision agriculture decision-support systems. Specifically, it proposes an Internet-of-Things (IoT) enabled framework that acquires real-time soil and ambient parameters from farm fields, relays the data through wireless protocols (Enhanced ShockBurst over nRF24L01 and Wi-Fi via ESP32) to the Blynk IoT Cloud, and executes an automated crop recommendation classifier.

The algorithmic core claims that an **Enhanced Gaussian Naive Bayes (EGNB)** architecture outperforms sophisticated tree-based ensemble models (Random Forest, Bagging, Gradient Boosting, and Decision Trees), achieving an accuracy of **99.55%** and an ROC/AUC score of 1.00 across 22 crop classes.

Phase 1 focuses on:
1. Replicating the machine learning pipeline with strict mathematical fidelity.
2. Auditing the candidate dataset against the paper's reported parameters.
3. Enforcing leak-free stratified cross-validation and independent held-out testing.
4. Comparing quantitative performance and diagnosing the source of the high accuracy.

---

## 3. Dataset Analysis, Provenance & Alternatives

### 3.1 Provenance of Current Dataset
The dataset utilized is the public [Crop Recommendation Dataset on Kaggle](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) curated by Atharva Ingle.

A forensic schema and statistical comparison reveals:
- **Total Records:** Exactly 2,200 instances.
- **Features:** 7 continuous numerical features:
  - `N` (Nitrogen ratio in soil, 0 – 140 mg/kg)
  - `P` (Phosphorus ratio in soil, 5 – 145 mg/kg)
  - `K` (Potassium ratio in soil, 5 – 205 mg/kg)
  - `temperature` (Ambient temperature in °C, 8.8°C – 43.7°C)
  - `humidity` (Relative humidity in %, 14.3% – 99.9%)
  - `ph` (Soil pH value, 3.50 – 9.94)
  - `rainfall` (Rainfall in mm, 20.2 mm – 298.6 mm)
- **Target Variable:** `label`, encompassing exactly 22 balanced crop categories (100 samples per class):
  *rice, maize, chickpea, kidneybeans, pigeonpeas, mothbeans, mungbean, blackgram, lentil, pomegranate, banana, mango, grapes, watermelon, muskmelon, apple, orange, papaya, coconut, cotton, jute, coffee*.
- **Data Integrity:** 0 missing values, 0 duplicate records.

This matches the descriptions, class names, sample counts, and feature ranges presented in Sections 4.1, 4.2, and 4.3 of Sawant et al. (2026).

### 3.2 Evaluation of Alternative Datasets
We evaluated whether an alternative or expanded dataset would be superior:
1. **Extended Multi-Region Agricultural Datasets:** (e.g., Indian Agriculture Crop Production Dataset, Kaggle `crop-yield-prediction-dataset`).
   - *Pros:* Incorporates state, district, season, and actual crop yield in tonnes/ha.
   - *Cons:* Does not align with the 7-feature / 22-class multiclass formulation of Sawant et al. Using it would break direct comparability with the base paper.
2. **Field IoT Sensor Datasets:** (e.g., UCI Smart Agriculture IoT Dataset).
   - *Pros:* Contains real, noisy sensor telemetry with timestamps.
   - *Cons:* Does not contain crop recommendation ground truth across 22 crop varieties.

**Conclusion:** For reproducing the base paper, Atharva Ingle's Crop Recommendation Dataset is the canonical dataset required. For Phase 2 (system extensions and robust real-world adaptation), expanding to include soil type and seasonal weather forecasts represents a logical enhancement.

---

## 4. Methodology & Implementation Protocol

### 4.1 Model Implementations

1. **Enhanced Gaussian Naive Bayes (EGNB):**
   - The paper describes EGNB as a combination of `StandardScaler` and `GaussianNB` with variance smoothing `var_smoothing = 1e-8`.
   - Implemented as a scikit-learn `Pipeline([('scaler', StandardScaler()), ('gnb', GaussianNB(var_smoothing=1e-8))])`.
   - Preprocessing is fitted exclusively within each training fold to eliminate data leakage.

2. **Random Forest Classifier:**
   - 100 decision trees (`n_estimators=100`), splitting criterion `criterion='gini'`.
   - Multithreaded execution (`n_jobs=-1`), fixed random seed (`seed=42`).

3. **Bagging Classifier:**
   - Bootstrap aggregating ensemble using `DecisionTreeClassifier` as base estimators.
   - Fixed random state for base estimators and ensemble.

4. **Decision Tree Classifier:**
   - Single CART estimator with `criterion='gini'`, random state 42.

5. **Gradient Boosting Classifier:**
   - Sequential boosting estimator using regression trees under deviance loss.

6. **Plain Gaussian Naive Bayes (Diagnostic Ablation):**
   - Unscaled `GaussianNB(var_smoothing=1e-9)` evaluated on raw features to assess the empirical contribution of scaling and variance smoothing.

### 4.2 Validation Protocol
- **Dataset Partitioning:** 80% training (1,760 records), 20% held-out test (440 records), stratified by class label (`random_state=42`).
- **Cross-Validation:** 5-fold Stratified Cross-Validation performed solely on the training partition.
- **Held-Out Testing:** Evaluated once on the unseen 440-sample test partition after training.
- **Metrics Tracked:** Classification Accuracy, Macro Precision, Macro Recall, Macro F1-score, Weighted Precision/Recall/F1, Confusion Matrix, and One-vs-Rest ROC/AUC.

---

## 5. Detailed Experimental Results

### 5.1 Training Set 5-Fold Cross-Validation Performance

| Model | CV Accuracy (Mean +/- Std) | CV Macro F1 (Mean +/- Std) | CV Training Time |
| :--- | :---: | :---: | :---: |
| **EGNB** | **99.49% +/- 0.42%** | **99.49% +/- 0.42%** | 6.8 s |
| **Random Forest** | 99.38% +/- 0.61% | 99.37% +/- 0.61% | 6.4 s |
| **Bagging** | 99.15% +/- 0.54% | 99.15% +/- 0.54% | 5.6 s |
| **Gradient Boosting** | 98.69% +/- 0.34% | 98.70% +/- 0.34% | 22.9 s |
| **Decision Tree** | 98.52% +/- 0.68% | 98.52% +/- 0.68% | 0.4 s |
| *Plain GNB (Ablation)* | 99.49% +/- 0.42% | 99.49% +/- 0.42% | 0.1 s |

### 5.2 Held-Out Test Set Performance (N = 440)

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **EGNB** | **99.55%** | **99.59%** | **99.55%** | **99.54%** | **99.54%** |
| **Random Forest** | **99.55%** | 99.57% | 99.55% | 99.55% | 99.55% |
| **Bagging** | 98.86% | 98.90% | 98.86% | 98.86% | 98.86% |
| **Gradient Boosting** | 98.86% | 98.97% | 98.86% | 98.87% | 98.87% |
| **Decision Tree** | 97.95% | 98.06% | 97.95% | 97.94% | 97.94% |
| *Plain GNB* | 99.55% | 99.59% | 99.55% | 99.54% | 99.54% |

### 5.3 Comparison With Authors' Published Results

| Model | Metric | Paper Published | Our Reproduction | Delta | Status |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **EGNB** | Accuracy | 99.55% | 99.55% | 0.00% | Exact Match |
| | Precision | 99.56% | 99.59% | +0.03% | Exceeds |
| | Recall | 99.55% | 99.55% | 0.00% | Exact Match |
| | F1-Score | 99.54% | 99.54% | 0.00% | Exact Match |
| **Random Forest** | Accuracy | 99.32% | 99.55% | +0.23% | Exceeds |
| **Bagging** | Accuracy | 99.09% | 98.86% | -0.23% | Close (-1 sample) |
| | Precision | 99.12% | 98.90% | -0.22% | Close |
| | Recall | 99.09% | 98.86% | -0.23% | Close |
| | F1-Score | 99.09% | 98.86% | -0.23% | Close |
| **Gradient Boosting** | Accuracy | 98.18% | 98.86% | +0.68% | Exceeds |
| | F1-Score | 98.19% | 98.87% | +0.68% | Exceeds |

### 5.4 Receiver Operating Characteristic (ROC/AUC)
For the EGNB model, one-vs-rest binary ROC curves were computed across all 22 crop classes. The mean Area Under Curve (AUC) achieved is **1.0000**, matching Figure 11 in the paper. Every individual crop class achieves an AUC between 0.9998 and 1.0000.

### 5.5 Error Analysis & Confusion Matrix
On the 440 held-out test samples (20 samples per class):
- EGNB misclassifies only **2 out of 440** instances:
  1. 1 instance of *jute* predicted as *rice* (both require high humidity >80% and high rainfall >180mm).
  2. 1 instance of *rice* predicted as *jute*.
- All other 20 crop classes achieve **100% precision and recall**.
- The Random Forest model likewise misclassifies only 2 instances.

---

## 6. Critical Analysis & Technical Insights

1. **Ablation Insight on StandardScaler with Naive Bayes:**
   - In theoretical Gaussian Naive Bayes, feature scaling by a fixed affine transformation ($z = (x - \mu)/\sigma$) does not mathematically alter the relative likelihood ratios because the Gaussian probability density function normalizes by $\sigma$.
   - The diagnostic run confirmed that `PlainGNB` (unscaled) achieved identical test accuracy (99.55%) on this dataset. The `StandardScaler` provides defensive numerical conditioning against extreme floats when combined with `var_smoothing=1e-8`.

2. **High Dataset Separability:**
   - Atharva Ingle's crop recommendation dataset features well-separated clusters in feature space (e.g., apple and grapes require very high potassium $K > 190$, cotton requires specific nitrogen-phosphorus ratios, and watermelon requires distinct humidity levels).
   - This natural cluster separation explains why all five algorithms achieve >97.9% accuracy.

3. **IoT Sensor vs Dataset Input Gap:**
   - The paper describes physical sensors for soil moisture, soil temperature, and NPK, but the ML model accepts atmospheric temperature, relative humidity, and rainfall.
   - In real-world agricultural deployments, live sensors alone cannot provide seasonal rainfall forecasts without external meteorological API integration.

---

## 7. Deliverables & Reproducibility Verification

1. **Automation Script:** `run_experiment.py` enables single-command reproduction of all audits, CV splits, test evaluations, figures, and comparison tables.
2. **Inference CLI:** `python -m src.crop_reproduction.predict --example` provides instant seven-feature crop recommendations with top-5 confidence intervals.
3. **Artifacts Generated:** All confusion matrices (`confusion_matrix_*.png`), classification reports (`classification_report_*.txt`), ROC curves (`roc_curves_EGNB.png`), and run manifests (`run_manifest_latest.json`) are programmatically produced and saved.
