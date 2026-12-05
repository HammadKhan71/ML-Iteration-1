# Phase 2 implementation status

Updated 2026-12-05. Update this file after every implementation prompt. Follow [the research protocol](RESEARCH_PROTOCOL.md).

| Prompt | Status | Remaining work |
| --- | --- | --- |
| 01 Foundation | Complete | None |
| 02 Corruption | Complete | None |
| 03 Gaussian models | Complete | Prompt 04: independent development-only robustness evaluation |
| 04 Robustness | Planned | Development-only comparisons |
| 05 Conformal | Planned | Implement and test |
| 06 Reliability | Planned | Separate provisional calibration/evaluation within development data |
| 07 Acquisition | Planned | All 16 static subsets and controlled entropy comparison |
| 08 Final evaluation | Planned, locked | Freeze decisions, final calibration, then final testing |
| 09 Dashboard/report | Planned | Present verified artifacts and limitations |

## Prompt 01 implementation

Created independent package files under `phase2/`, including `src/foundation.py`, `run_foundation.py`, `configs/foundation.yaml`, `tests/test_foundation.py`, requirements and README. Scaffolded separate data, splits, results and models directories. Added audit handoff and machine-readable blocked status under `results/audit/`.

The source checksum is required before applying historical row indices. The configured split sizes are 990 fit, 242 development, 528 final calibration and 440 locked test records. These are design settings pending verification against the original CSV. Unit tests verify the split contract on synthetic records.

No measured Phase 2 classification, coverage or acquisition results exist. The source CSV is missing. A download attempt failed with DNS resolution unavailable. The prior smoke test passed all 8 tests using synthetic fixtures.

## Safeguard revision

Updated every prompt to reference this tracker and the research protocol. Prompt 04 uses development records. Prompt 06 reserves final calibration and test data and uses separate provisional calibration/evaluation portions within development. Prompt 08 requires a freeze manifest and test-access log. Prompt 07 requires all 16 fixed soil subsets and matched entropy controls.

Changed foundation predictive evaluation to the development partition. Fresh historical test reproduction is deferred to Prompt 08. Source integrity audits may inspect all source records. The earlier foundation code included test evaluation, but real-data execution was blocked before predictions were produced. Phase 1 historical test inspection remains a disclosed limitation.

The protocol documents marginal coverage, individual-farm limitations, shift limitations, provisional intermediate sets, independent calibration, and the stratified sampling caveat. Negative or inconclusive results must be retained.

## Colab connection

`python -m pip show uv` reports uv 0.13.9. `python -m uv --version` succeeds. `Get-Command codex,uv` finds neither command on PATH. The conventional npm Codex command path is absent. The active tool registry contains no Colab tools. MCP registration, notebook connection and remote GPU verification are blocked in this session.

Added `notebooks/00_runtime_check.ipynb` with Python/package/GPU inspection and a smoke calculation. Remote execution remains unverified. Current model libraries execute on CPU; GPU use requires a validated backend implementation.

The official server requires a local client with `notifications/tools/list_changed` support. Its configuration uses `uvx` with `git+https://github.com/googlecolab/colab-mcp`. Reference https://github.com/googlecolab/colab-mcp.

## Next-stage decisions

Latest verification completed after the safeguard revision. `python -m pytest phase2/tests -q` passed all 8 tests in 5.86 seconds. The audit integration test spies on final estimator predictions and verifies that both models receive exactly the development row indices. The notebook JSON parsed and its Python cell compiled successfully. The Phase 1 diff check remained clean. The foundation runner again recorded a missing-CSV blocker and produced no research predictions.

Retain seed 42 and split sizes. Near-duplicate threshold 0.05 and development seeds 42/43/44 are configurable audit settings. Obtain the source CSV and rerun the foundation before claiming the real-data audit complete. Enable Colab MCP in a compatible local client and run the runtime-check cell before expensive notebook experiments.

## Handoff entry template

For each future prompt, record date, status, files created/modified, exact verification commands, passed/failed checks, measured results with partition and artifact paths, unresolved blockers, assumptions/decisions and the next authorized action. Keep historical entries when outcomes change.

## Dataset retrieval follow-up

Verified the Kaggle URL in Phase 1 data.py. Direct Kaggle API download failed with DNS resolution unavailable. Browser access succeeded and the dataset page lists Crop_recommendation.csv. Selecting Download dataset as zip redirected to Kaggle sign-in. Download is pending user authentication in the retained browser tab. No CSV was obtained or new model results produced.


## README command verification

Ran python run_experiment.py as requested. It exited with code 1 during load_dataset with FileNotFoundError for data/raw/Crop_recommendation.csv. The current README requires downloading the CSV first. The current loader reads a local CSV and contains no automatic downloader. No training or test evaluation occurred. Direct unauthenticated Kaggle API retrieval was also attempted and failed at DNS resolution. Data remains blocked by network access in the terminal.


## Kaggle CLI verification

Executed python -m pip install kaggle because pip was absent from PATH. Kaggle 2.2.4 and its dependencies were already installed. Ran the installed Scripts/kaggle.exe with datasets download -d atharvaingle/crop-recommendation-dataset -p phase2/data --unzip. The CLI exited with code 1 because api.kaggle.com failed DNS resolution (Errno 11001) while refreshing existing authentication. No new login was requested and no dataset was downloaded. Foundation remains data blocked.


## Local dataset copied to Phase 1 data folder

Found the already-downloaded 150,034-byte CSV at phase2/data/Crop_recommendation.csv. Copied it unchanged to data/raw/Crop_recommendation.csv as requested. Source and destination SHA-256 both match the Phase 1 expected hash 54a5a6e5408668e668667efc50de2fc867c1b875e0431b4f54dd331b0a109a4e. This local copy places the dataset in Phase 1's documented data folder. Phase 2's runner still expects its isolated copy under phase2/data unless passed --csv data/raw/Crop_recommendation.csv.


## Prompt 01 real-data completion

Status: **Complete**. The checksum-matching dataset is saved in Phase 2 data and the foundation runner completed. Audit findings: 2,200 rows; 22 balanced classes; zero nulls, exact duplicates or near-duplicate pairs at distance 0.05. Exact splits: 990 fit, 242 development, 528 calibration and 440 locked test. Split manifest: `phase2/data/splits/foundation.json`.

Measured development results: EGNB and plain GNB each scored 100% accuracy and macro F1 on development records after fitting on 990 records. Five-fold CV over the fitting subset found all seven features best at 99.596% accuracy and 99.593% macro F1. Across shuffle seeds 42–44, both model implementations matched, with CV accuracy 99.495%–99.596% and macro F1 99.493%–99.595%. These are fitting-CV and development results, not test results. No locked-test prediction was made.

Artifacts: `phase2/results/audit/` includes the dataset audit, duplicate-pair report, baseline metrics, CV feature subsets, seed sensitivity, correlation and feature-distribution plots, and development confusion matrices. Earlier blocker status is resolved.

Verification command: `python -m phase2.run_foundation` completed with exit code 0. Next: Prompt 02, build the reproducible corruption engine using this split manifest.



## Prompt 02 — Corruption engine

Status: **Complete**. Updated the summary table so Prompt 01 is Complete. Earlier entries documenting the CSV/network blocker remain as historical records. Prompt 02 creates `src/corruption.py`, `configs/corruption.yaml`, `experiments/e02_corruption.py`, and `tests/test_corruption.py`. The engine includes seeded MCAR, MAR, MNAR, all S1–S8 masks, Gaussian noise at the six requested multipliers, six climate shifts, and three combined simulated scenarios. Results carry stable row IDs, scenario IDs, masks, metadata, injected variance and assumed variance. Hidden feature references and labels are saved in separate files from model observations.

Foundation verification: source SHA-256 `54a5a6e5408668e668667efc50de2fc867c1b875e0431b4f54dd331b0a109a4e`; split manifest sizes verified as 990 fit, 242 development, 528 calibration and 440 locked test. The existing eight foundation tests passed before Prompt 02. The full Phase 2 suite now passes 23 tests.

Exact commands: `python -m pytest phase2/tests -q` (23 passed); `python -m phase2.experiments.e02_corruption` (exit code 0); `git diff --exit-code -- README.md configs src outputs report requirements.txt run_experiment.py` (Phase 1 tracked implementation paths clean).

Generated only on the 242 policy/development rows. Manifest records 47 scenarios for seed 42 and confirms calibration and locked test were unused. Fit-only means and standard deviations supply corruption scales. MCAR masks cells independently. MAR affects N/P/K/pH and depends on fitting-standardized temperature, which is kept observed. MNAR uses a logistic missing probability driven by the standardized hidden value of each target feature. Its target marginal rate is a design parameter; realized rates vary by mechanism and finite sample. Climate shifts precede additive Gaussian noise, which precedes missingness. The assumed noise multiplier is half the injected multiplier in selected simulation scenarios as an illustrative mismatch, not an empirical sensor calibration.

Outputs are under `phase2/results/corruption/`: development observations, masks, separate hidden and label references, missingness and noise summaries, manifest, and six plots. The source CSV was read unchanged. No final calibration or locked-test rows were used. Held-out feature-range evaluation remains a separately planned protocol and was not run.

No measured crop-model robustness conclusions were produced. The generated perturbations are simulations. Next authorized step is Prompt 03, correlation-aware Gaussian models. Do not interpret the corruption artifacts as field sensor validation.


## Prompt 03 - Correlation-aware Gaussian classifiers

Status: **Complete** (2026-12-05). The opening status table now correctly marks Prompt 02 Complete; its historical blocker entries above are preserved. Verified the original CSV SHA-256 as `54a5a6e5408668e668667efc50de2fc867c1b875e0431b4f54dd331b0a109a4e`, and verified partition sizes of 990 fit, 242 policy/development, 528 final calibration and 440 locked test. The saved Prompt 02 manifest has 47 simulated scenarios over only the 242 policy rows and sets `calibration_and_locked_test_used=false`. These 47 rows of experimental conditions are not 47 independently collected agricultural datasets.

Implemented `src/gaussian.py` with diagonal and full-covariance Gaussian likelihoods, population covariance estimates, shrinkage toward the diagonal, jitter, Cholesky evaluation, exact observed-submatrix marginalization, logsumexp posterior normalization, and a noise-aware prediction interface. The model accepts NaNs and an explicit Boolean mask, checks their consistency, handles all 128 masks, and returns fitted class priors when no feature is observed. M8 receives only assumed measurement variance from the scenario interface and converts original-unit variances to standardized units using the squared fitting scale. The model API does not accept labels, hidden original measurements or injected noise.

The model set includes the M0 historical EGNB reference (loaded as historical metrics only; not refit or re-predicted), Phase 2 EGNB fit on the 990 fitting rows, M1 plain Gaussian NB, M2 median-imputed EGNB, M3 KNN-imputed EGNB, M4 exact-marginal diagonal Gaussian NB, M5 median-imputed Random Forest, M6 median-imputed histogram gradient boosting, M7 regularized full covariance and M8 noise-aware full covariance. Scalers and imputers are part of their estimator pipelines and are fitted only on permitted fitting rows. All trained models use the same 990 fitting rows and sorted class order.

Shrinkage selection used three-fold CV within the 990 fitting records. The predeclared objective was mean macro-F1 over clean, 30% MCAR, weather-only structured observation, matched 20% Gaussian noise and combined 20% MCAR plus 10% Gaussian noise conditions. Corruption scales were recalculated from each fold's training rows; each validation fold's generated scenarios were reused across shrinkage candidates. The selected shrinkage was 0.50 (objective mean macro-F1 0.9465); clean-only sensitivity selected 1.00. This is a model-selection result, not a robustness-study conclusion. The mean absolute off-diagonal correlation across fitted class covariance matrices was 0.0576, indicating weak correlations in this representation; the full covariance benefit is not presumed.

Development-only smoke checks ran all trained models on clean rows, MCAR 30%, weather-only structured observations, completely missing inputs, matched 20% Gaussian noise, combined missingness/noise, and misspecified noise variance. Each scenario used the 242 policy rows. Clean smoke macro-F1 was 1.000 for M1-M5, M7, M8 and Phase 2 EGNB, and 0.9917 for M6. On fully missing inputs, the exact-marginal models M4/M7/M8 return class priors by construction; imputation baselines predict from their fitting-set imputations. Macro-F1 was 0.0040 for all models on this balanced development sample. These are debugging metrics only, not a complete robustness comparison. Full scenario metrics and predictions are under `results/gaussian/`.

Verification: `python -m pytest phase2/tests -q` passed all 41 tests (the previous 23 foundation/corruption tests plus 18 Gaussian tests); `python -m phase2.experiments.e03_gaussian` completed successfully; `git diff --exit-code -- README.md configs src outputs report requirements.txt run_experiment.py` confirmed Phase 1 tracked implementation and output paths are unchanged. Analytical tests compare likelihoods to SciPy, compare full posteriors to an independent reference, compare diagonal marginalization to GaussianNB, cover all 128 masks, noise scaling, zero-noise parity, singular covariance, normalized/extreme posteriors, invalid input rejection, deterministic fits and saved corruption compatibility. Numerical results are recorded in `results/gaussian/numerical_verification.json`.

Artifacts: `configs/gaussian.yaml`, `src/gaussian.py`, `experiments/e03_gaussian.py`, `tests/test_gaussian.py`, and `results/gaussian/` (serialized models, class means/covariances, diagnostics, shrinkage CV tables, development smoke results, model metadata, and learned covariance heatmaps). No final calibration predictions, calibration thresholds or locked-test predictions were produced. No unresolved implementation blockers. Prompt 04 is the next authorized step; it must conduct the independent robustness study and report negative results without changing the locked partitions.
