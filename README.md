# TERRA - Reliable, Cost-Aware Crop Recommendation

A machine learning research project that recommends crops from incomplete or noisy agricultural measurements, returns sets of plausible crops, and chooses which soil measurement to purchase next.

**Course:** Machine Learning (CS / AI)
**Instructor:** Mr. Ahmed Raza · **Department:** AI and DS · **Group:** 75
**Members:** Hammad Ullah Khan (24i-2539), Hunain Shahid (24i-0127)

## Run the dashboard

On Windows, double-click **[TERRA.exe](phase2/dashboard/dist/TERRA.exe)** if you have the packaged release. It opens the dashboard in your default browser. Python, Node and an internet connection are not required for the packaged app. The executable is a local build and is not tracked by Git; a fresh clone requires the source setup below.

Use **Close dashboard** in the top-right menu to stop the server. Closing only the browser tab leaves it running. The Windows executable is unsigned.

| Section | What you can do |
| --- | --- |
| Home | Understand the three contributions and measured results |
| Walkthrough | Follow all nine research stages, equations, methods and crop classes |
| Crop Explorer | Change available measurements, noise and missingness; compare crop probabilities and provisional sets |
| Measurement Lab | Compare A0-A8 policies, measurement costs, budgets and step-by-step acquisition traces |
| Results | Inspect frozen results, accuracy-cost frontiers, manuscript and technical audit |

The React dashboard opens with a live crop example. Compare all readings with weather only, or open the example in Crop Explorer. The optional Three.js field illustration is in the walkthrough. Live examples use development records and **provisional** conformal thresholds. Results loads the saved final evaluation.

See the [dashboard build instructions](phase2/dashboard/README.md) and [demo guide](phase2/dashboard/DEMO_GUIDE.md).

## Research contributions

1. **Robust Gaussian classification:** M4 marginalizes missing features using a diagonal covariance; M7 uses regularized full covariance; M8 also models observation noise. Selected covariance shrinkage is 0.50.
2. **Conformal prediction:** global split and observation-count Mondrian methods return candidate crop sets at 80%, 90%, 95% and 99% nominal coverage. Empty sets remain explicit.
3. **Adaptive measurement acquisition:** a conditional Gaussian mixture sampler estimates future measurements. The proposed A8 policy maximizes expected guarded prediction-set loss reduction per unit cost. Empty sets receive loss 23 for 22 classes. Comparators include full/no acquisition, random, cheapest-first, fixed-order, static subsets, entropy and unweighted conformal acquisition; an isolated privileged oracle is retained in research experiments.

Weather measurements are initially available; N, P, K and pH can be purchased. Costs are synthetic relative units, with equal, unequal and bundled schedules. Intermediate acquisition sets are provisional decision aids. Frozen terminal procedures receive independent final calibration.

## Dataset and evaluation

The [Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) contains **2,200 records, 22 crop classes and seven features**: N, P, K, temperature, humidity, pH and rainfall.

| Phase 2 partition | Records | Purpose |
| --- | ---: | --- |
| Fitting | 990 | Model fitting and fitting-only selection |
| Development | 242 | Exploratory comparisons, provisional calibration and policy selection |
| Final calibration | 528 | Independent terminal calibration after decisions were frozen |
| Test | 440 | Final Prompt 08 evaluation after freezing |

The exact dataset SHA-256 is `54a5a6e5408668e668667efc50de2fc867c1b875e0431b4f54dd331b0a109a4e`. Split indices are saved in `phase2/data/splits/foundation.json`. Final calibration and test evaluation are complete; the dashboard does not retrain models, recalibrate final thresholds or rerun final experiments.

## Saved final results

These tables come from the frozen CSV artifacts under [phase2/results/final/](phase2/results/final/). Repeated conditions and seeds reuse the same 440 test records; they are not independently collected farms.

### Robust classification

Macro F1 averaged over the declared clean, missing and noisy conditions; 10 seeds.

| Model | Clean F1 | Missing-input F1 | Noisy-input F1 |
| --- | ---: | ---: | ---: |
| Phase 2 EGNB* | 0.9909 | 0.5682 | 0.8171 |
| Median imputation* | 0.9909 | 0.5682 | 0.8171 |
| M4 - Diagonal Gaussian | 0.9909 | 0.8386 | 0.8171 |
| M7 - Full covariance | 0.9909 | 0.8381 | 0.8119 |
| M8 - Noise-aware | 0.9909 | 0.8381 | 0.9213 |

*Phase 2 EGNB uses fitting-only median imputation for missing inputs, so it duplicates the median baseline. Missing inputs and measurement noise are different experimental families.

### Conformal reliability

95% nominal target, averaged over 24 matched conditions and 10 seeds. Each row aggregates 105,600 record-condition-seed outcomes from 440 unique test records.

| Model | Method | Coverage | Mean set size | Empty rate |
| --- | --- | ---: | ---: | ---: |
| M4 - Diagonal Gaussian | Global | 95.81% | 3.441 | 1.37% |
| M4 - Diagonal Gaussian | Mondrian | 95.75% | 3.574 | 1.54% |
| M7 - Full covariance | Global | 95.83% | 3.453 | 1.19% |
| M7 - Full covariance | Mondrian | 95.76% | 3.583 | 1.39% |
| M8 - Noise-aware | Global | 95.73% | 2.477 | 1.23% |
| M8 - Noise-aware | Mondrian | 95.63% | 2.607 | 1.43% |

M8/global returned 28.03% smaller average sets than M4/global, with slightly lower average coverage. Full covariance alone showed no consistent advantage. Temperature scaling worsened average development probability quality; calibration mismatch reduced reliability.

### Adaptive acquisition

Selected **noisy scenario, relative cost schedule B, budget 11**, M8/global, three corruption seeds. Acquisition uses a provisional 90% objective; terminal sets use independent 95% calibration. Budget is a ceiling, not a required spend.

| Policy | Accuracy | Final coverage | Mean set size | Mean cost |
| --- | ---: | ---: | ---: | ---: |
| A0 - Full acquisition | 98.86% | 95.53% | 0.958 | 11.000 |
| A1 - No acquisition | 85.08% | 95.83% | 1.403 | 0.000 |
| A2 - Random | 95.76% | 96.29% | 1.030 | 1.617 |
| A3 - Cheapest first | 95.83% | 96.67% | 1.039 | 1.224 |
| A4 - Fixed order | 95.68% | 96.29% | 1.033 | 2.078 |
| A5 - Static subset | 96.97% | 95.00% | 0.964 | 7.000 |
| A6 - Entropy | 96.14% | 96.97% | 1.031 | 1.086 |
| A7 - Unweighted conformal | 91.52% | 96.06% | 1.176 | 0.548 |
| A8 - Proposed A8 | 90.00% | 96.06% | 1.220 | 0.354 |

A8 spent less than entropy acquisition but achieved lower point accuracy in this comparison. It is not universally superior. Mean set sizes below one can include empty sets; consult empty-set rates and intervals in the full CSVs. Overall H1-H3 assessments are **mixed**.

## Source setup

The current implementation and packaged release were verified with Python 3.12 on Windows, using the local CPU. A GPU or Colab is unnecessary for this NumPy/SciPy/scikit-learn backend.

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r phase2/dashboard/requirements.txt
```

The fitted models, provisional thresholds and frozen result artifacts must be present. Place the exact CSV under `phase2/data/` when working with research source routines. See [Phase 1 dataset instructions](data/README.md) for the original data layout. Restore missing saved artifacts from the original project rather than selecting new policies using final-test outcomes.

Build the frontend with Node/npm and Bun installed:

```powershell
cd phase2/dashboard/frontend
npm ci --offline --ignore-scripts --no-audit --no-fund
bun run build
cd ../../..
python -m phase2.dashboard.prepare
python phase2/dashboard/launcher.py
```

React, React DOM, scheduler and Three.js packages are vendored with integrity metadata for offline installation. The app makes no runtime CDN requests.

Build a single Windows executable:

```powershell
python -m phase2.dashboard.package --full
```

Presentation-only refreshes can reuse an existing release; details are in the dashboard README. Regenerable build caches can be removed; models, thresholds, measured results and offline dependencies are required.

## Verification and reproducibility

```powershell
python -m pytest phase2/tests -q
```

The latest complete suite passed **146 tests**. The refactor also passed seven React server-render checks and the executable self-test, which verified 88 embedded assets, inference and deterministic research replay. Server rendering excludes effects and WebGL. Earlier interactive browser checks are recorded separately.

- [Final freeze manifest](phase2/results/final/freeze_manifest.json): decisions and 67 hashed original inputs.
- [Research protocol](phase2/RESEARCH_PROTOCOL.md): data access, calibration assumptions and comparison rules.
- [Implementation history](phase2/IMPLEMENTATION_STATUS.md) and [research registry](phase2/RESEARCH_REGISTRY.json): decisions, commands and stage outcomes.
- [Refactor verification](phase2/dashboard/artifacts/refactor_verification.json): cleanup inventory, checks and known Windows file lock.
- [Numerical claim ledger](phase2/dashboard/artifacts/claim_verification.json): reported values checked against saved tables.

The nine implementation stages are complete. Old phase instruction prompts have been removed after completion; protocols, scientific findings and implementation history remain available.

## Manuscript

Read the [eight-page manuscript PDF](phase2/manuscript/Crop_Research_Manuscript.pdf) or [editable Markdown companion](phase2/manuscript/Crop_Research_Manuscript.md). Tables and figures are generated from measured artifacts.

```powershell
python -m phase2.manuscript.build
```

Rendered pages are saved under `phase2/manuscript/previews/`; `verification.json` records manuscript checks. The manuscript is a research project document, not a claim of peer-reviewed acceptance. Confirm authors, affiliations, venue formatting and licensing before external submission.

## Repository guide

| Path | Contents |
| --- | --- |
| `src/crop_reproduction/`, `configs/phase1.yaml`, `run_experiment.py` | Original Phase 1 reproduction |
| `outputs/`, `models/`, `report/` | Preserved Phase 1 metrics, models and report |
| `phase2/src/`, `phase2/experiments/`, `phase2/configs/` | Scientific implementation and experiment runners |
| `phase2/data/`, `phase2/results/` | Verified splits, provenance and measured artifacts |
| `phase2/tests/` | Mathematical, simulator, protocol and dashboard tests |
| `phase2/dashboard/frontend/src/` | React pages, shared components, controller, API helpers, walkthrough and styles |
| `phase2/dashboard/backend/`, `launcher.py`, `package.py` | FastAPI inference, launch and packaging (inside dashboard/) |
| `phase2/manuscript/` | Manuscript source, PDF and rendered previews |

## Phase 1 reproduction

The original implementation reproduces the selected paper's EGNB pipeline with StandardScaler and GaussianNB (`var_smoothing=1e-8`), plus Random Forest, Bagging, Decision Tree and Gradient Boosting. It uses a stratified 1,760/440 split and five-fold training cross-validation. The saved EGNB test accuracy is **99.55%** and macro F1 is **99.54%**. Phase 2 uses its own fitting partition, so its results are a separate evaluation.

```powershell
python -m pip install -r requirements.txt
python run_experiment.py --cfg configs/phase1.yaml --csv data/raw/Crop_recommendation.csv
python -m src.crop_reproduction.predict --example
```

Running the original experiment regenerates Phase 1 outputs; it is not required to launch the dashboard. The [Phase 1 short report](report/PHASE1_SHORT_REPORT.md) documents the reproduction.

Selected paper: Sawant, N. R., Kumar, A., Pant, S., & Kotecha, K. (2026), *An IoT-driven machine learning system for real-time smart crop recommendation and optimization in precision agriculture*, Discover Artificial Intelligence. [DOI: 10.1007/s44163-026-00896-y](https://doi.org/10.1007/s44163-026-00896-y). [Project repository](https://github.com/HammadKhan71/ML-Iteration-1).

## Interpretation and limitations

Development results are exploratory. Phase 1 previously inspected the historical test partition; fixed stratified class quotas, repeated synthetic corruptions and intervals conditional on fitted thresholds limit interpretation. Standard conformal coverage requires appropriate exchangeability assumptions and does not guarantee a correct recommendation for each farm or under arbitrary shift. Simulated climate perturbations do not establish real-world climate adaptation. Costs are relative units, not monetary savings. Satellite and live IoT integration remain future work.

The public dataset matches the paper's described structure; this does not establish that it is the exact original author-supplied data. Check dataset and paper licensing before redistribution. Vendored frontend packages retain their MIT notices.
