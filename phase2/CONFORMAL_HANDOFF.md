# Prompt 05: conformal implementation

Run from the repository root:

```powershell
python -m pytest phase2/tests -q --junitxml=phase2/results/conformal/test_results.xml
python -u -m phase2.experiments.e05_conformal
```

`src/conformal.py` implements LAC scores (1 minus candidate probability), exact order-statistic quantiles, inclusive prediction sets, split and observation-count Mondrian calibration, optional temperature scaling and reliability metrics. It accepts posterior matrices in a declared class order, so other compatible classifiers can use the same interface. Inference accepts probabilities and masks only; it never takes labels or hidden measurements. Always pass the model's `classes_` as the `classes` keyword at inference to detect reordered columns.

```python
cp = ConformalPredictor(model.classes_, alpha=.1, mondrian=True, min_support=20)
cp.fit(calibration_probabilities, development_labels, calibration_masks,
       partition="development", provenance={"row_ids": development_calibration_ids})
sets = cp.predict_sets(candidate_probabilities, candidate_masks, classes=model.classes_)
sizes = cp.set_sizes(candidate_probabilities, candidate_masks, classes=model.classes_)
```

For acquisition, flatten candidate/outcome samples into rows and repeat the corresponding seven-feature Boolean masks. `thresholds_for` selects group thresholds, and `set_sizes` evaluates the entire batch without labels. Freeze provisional JSON artifacts with their model/scenario metadata. Final thresholds must never influence acquisition policy selection.

## Declared choices

- Targets: 80%, 90% (primary), 95% (sensitivity), 99%.
- Rank: ceil((n+1)(1-alpha)), evaluated with decimal arithmetic to avoid floating-point integer-boundary errors. No interpolation. Rank greater than n yields positive infinity.
- Mondrian G1: 0–2 observed features; G2: 3–4; G3: 5–7. Minimum support is 20 original calibration records per group, fixed before smoke evaluation. Smaller or unseen groups return every label. Rank overflow also returns every label.
- Empty sets are preserved. The example abstention rule is any set size other than one; empty-set rate is reported separately.
- Coverage gap is empirical minus nominal coverage. Brier score sums squared errors across all classes and averages over records. NLL clips probabilities at 1e-15. ECE uses 10 equal-width top-label-confidence bins, includes confidence 1 in the last bin and reports bin counts. Undefined conditional rates are JSON null.
- Strict JSON threshold serialization uses null to represent positive infinity; metadata declares this convention. Artifacts must reside in a directory named `provisional` or `final`; loading checks the expected stage. Calibration partition must agree with stage. Callers remain responsible for genuine provenance and freezing authorization.
- Temperature scaling optimizes scalar temperature over log-temperature [-4,4] using SciPy. Zero probabilities are floored to 1e-15 before log transformation. It is optional and does not establish conformal validity. Scalar temperatures, row IDs and model/scenario associations are saved separately.

## Smoke data and outputs

The source bytes are hashed against Phase 1 provenance. CSV parsing skips every reserved final-calibration/test row; only fit/development rows become data frames. Existing models remain fitted on 990 records. Seed 202605 permutes the 242 development row IDs into 44 temperature-fitting, 110 provisional-threshold and 88 smoke-evaluation records. These roles are disjoint and reproducible; development data have already been examined during Prompt 04.

The smoke runner uses six synthetic conditions (clean, MCAR30, weather only, no observations, noise20, combined), M4/M7/M8 and M2, both scaling choices, both conformal variants and four targets. Each threshold is calibrated for its own scenario, with one observation per calibration row. This generates 384 provisional artifacts and 33,792 repeated-record prediction-set examples. They are not independent data, and this is not the complete E5 reliability experiment.

`results/conformal/` contains role assignments, configuration, temperature metadata, group support, prediction sets, example sets, metrics with denominators, numerical fixtures, test results and verification metadata. `provisional/` contains thresholds. No final threshold artifacts are generated.

At 90%, unscaled clean M4/M7/M8 split sets cover 78/88 records with mean size 78/88 and 10 empty sets. M4 under MCAR30 covers 66/88 with split sets and 76/88 with Mondrian sets (mean sizes 0.75 and 2.0909 respectively). Unobserved-input M4/M7/M8 sets include all 22 labels and cover 88/88. Such smoke results can miss the nominal target; do not adjust thresholds to force observed coverage. Full-set fallback improves conservatism at the expense of usefulness.

## Limits and next step

Standard conformal coverage requires appropriate exchangeability assumptions. Observation-count Mondrian calibration does not guarantee coverage for every exact mask. It is not a correctness guarantee for each individual farm or under arbitrary distribution shift. This benchmark's fixed class quotas and previously reused development records require qualified interpretation. Final calibration stays reserved until Prompt 08 after freezing the terminal procedure.

Prompt 05 is mathematically verified. Prompt 06 should independently design and run the development reliability evaluation, compare scaling and set efficiency, and report group support and negative outcomes. Neither Prompt 06 nor acquisition or final calibration was executed here.
