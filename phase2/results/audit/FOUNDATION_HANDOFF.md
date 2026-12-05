# Foundation handoff

## Repository integration

Phase 1 lives at the repository root. Its tracked files have no changes. Phase 2 has an independent package, runner, configuration, tests, requirements, data and model directories. Historical config and result artifacts are read as references. New artifacts are written under `phase2/`.

## Verification

- `python -m pytest phase2/tests -q` completed with 8 passing tests.
- The synthetic audit smoke test exercises all 127 feature subsets, the baseline evaluation rows, and confusion-matrix generation in a temporary directory.
- Provenance tests reject reordered bytes, and split tests verify exact sizes, balance, overlap rejection and reproducibility.
- `git diff --exit-code -- README.md configs src outputs report requirements.txt run_experiment.py` completed successfully with no changes.
- `python -m phase2.run_foundation` exited with status 1 and recorded the missing dataset in `status.json`.

## Pending dataset verification

The source CSV is absent from the repository and the checked Desktop/Downloads locations. A public mirror download failed because DNS resolution was unavailable. No source data or Phase 2 research results were generated. Real-data audit, saved split manifest, baseline reproduction and feature analysis remain pending until the checksum-matching CSV is available.

Place it at `phase2/data/Crop_recommendation.csv` and run `python -m phase2.run_foundation`. The runner verifies the historical SHA-256 before applying positional indices. It saves the 990/242/528/440 split and generates audit artifacts. Inspect flagged duplicate pairs and reproduction deltas before starting experimental comparisons.

## Choices for review

Near duplicates use distance at most 0.05 in fitting-standardized feature space. Development CV uses seeds 42, 43 and 44. These are configurable audit settings. The split seed remains 42. The original test has been inspected in Phase 1, so reuse is a research limitation even though Phase 2 development keeps it separate.


## Revised evaluation protocol

The new research protocol supersedes the earlier foundation evaluation design. The runner now evaluates EGNB/GNB on the 242 development records only. Fresh historical test reproduction is deferred to Prompt 08 after freezing. The test subset is still checked for dataset integrity and split membership. Current verification and Colab blockers are tracked in `phase2/IMPLEMENTATION_STATUS.md`.

## Prompt 01 real-data completion — 2026-12-05

The checksum-matching CSV is now available at `phase2/data/Crop_recommendation.csv`. `python -m phase2.run_foundation` completed successfully. The saved manifest records the source checksum and exact Phase 1 split checksum. The 990 fitting, 242 policy-development, 528 final-calibration and 440 locked-test partitions were created with seed 42 and verified as balanced, disjoint and exhaustive.

Dataset audit: 2,200 rows, seven numeric features, 22 classes with 100 records each, zero nulls, zero exact duplicates, and zero pairs within the configured 0.05 near-duplicate distance. Fit-only 5-fold CV over all 127 feature subsets found the full seven-feature subset highest, with 99.596% accuracy and 99.593% macro F1. This is development analysis, not final-test performance. Across CV shuffle seeds 42–44, EGNB and plain GNB match: accuracy ranges 99.495%–99.596%, macro F1 ranges 99.493%–99.595%. Both models scored 100% accuracy and macro F1 on the 242 development partition after training on 990 fitting rows.

Artifacts: `phase2/data/splits/foundation.json` and `phase2/results/audit/`. The test partition was not used for model fitting or predictive evaluation. No Phase 2 locked-test score has been produced.

The earlier handoff text above reflects the prior missing-data state. This completion entry supersedes its pending-dataset statements.
