# Phase 2 foundation

Phase 2 is an independent Python package in this directory. The root runner, source, config, reports, models and outputs belong to Phase 1. The foundation reads the historical config, audit, split indices and metrics as reference artifacts. It writes exclusively within `phase2/` and uses its own model definitions.

## Run

From the repository root, install dependencies and run the checks.

```powershell
python -m pip install -r phase2/requirements.txt
python -m pytest phase2/tests -q
python -m phase2.run_foundation
```

Place the original `Crop_recommendation.csv` under `phase2/data/`, or pass `--csv` with its existing path. The recorded dataset source is https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset.

The required SHA-256 is `54a5a6e5408668e668667efc50de2fc867c1b875e0431b4f54dd331b0a109a4e`. Matching the exact bytes establishes the row ordering associated with the historical positional indices. A mismatch stops execution before those indices are applied. A missing CSV produces a blocked status file.

## Experimental protocol

Keep the original 440 test positions. Stratify its 1,760 training positions into 990 fitting rows, 242 policy-development rows, and 528 calibration rows. Save provenance and indices under `data/splits/foundation.json`. All exploratory plots, class correlations and 127 subset CV comparisons use fitting rows only. Near-duplicate checks cover all rows as a leakage audit, using Euclidean distance after fitting-only scaling and a configurable threshold of 0.05. Flagged pairs are evidence for review.

The foundation baseline table trains on 990 fitting rows and evaluates on 242 development rows. Historical Phase 1 test results remain references. Fresh test reproduction and final predictive evaluation are deferred to Prompt 08 after freezing. The test was inspected during Phase 1, which should be disclosed in the paper. Follow [the research protocol](RESEARCH_PROTOCOL.md) and record progress in [implementation status](IMPLEMENTATION_STATUS.md).

## Outputs and current status

Results belong under `results/audit/`. A completed run generates dataset statistics, duplicate pairs, class correlation CSV/heatmaps, fitting distributions, feature subset CV, baseline metrics and confusion matrices. `status.json` distinguishes blocked, running and complete states.

The current checkout lacks the dataset. Network download failed with a DNS error. Dataset-dependent audit, splits and baseline reproduction require the exact CSV. Unit tests use synthetic fixtures to verify the split sizes, stratification, provenance and rejection behavior. Synthetic fixtures supply correctness evidence only.
