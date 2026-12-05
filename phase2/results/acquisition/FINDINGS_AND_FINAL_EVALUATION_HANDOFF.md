# Prompt 07 acquisition implementation and pilot

All three contributions are implemented. These are limited exploratory development results, not final E6/E7 validation. Threshold fitting uses 121 development rows; static/confidence selection uses 99 separate development rows; the pilot has one record per class (22 original records), reused over configurations. Final calibration and test are unused.

## Primary pilot averages

Equal-weight average across clean/noisy scenarios, three synthetic relative-cost schedules and five budgets per schedule. Costs are relative units; schedules have different scales. This overview includes zero budgets and the full-or-none A0 baseline. Use budget/scenario tables for fair cost-effectiveness comparisons. Point accuracy is computed even when the application abstains.

| Policy | Point accuracy | Provisional coverage | Mean set size | Empty rate | Mean cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| A0 | 0.9227 | 0.7909 | 0.8318 | 0.1682 | 1.5333 |
| A1 | 0.9091 | 0.7500 | 0.7955 | 0.2045 | 0.0000 |
| A2 | 0.9439 | 0.8864 | 0.9182 | 0.0818 | 0.6212 |
| A3 | 0.9439 | 0.8712 | 0.9121 | 0.0879 | 0.4470 |
| A4 | 0.9455 | 0.8788 | 0.9182 | 0.0818 | 0.6773 |
| A5 | 0.9576 | 0.8833 | 0.9061 | 0.0939 | 3.0667 |
| A6 | 0.9455 | 0.8848 | 0.9303 | 0.0697 | 0.3848 |
| A7 | 0.9455 | 0.8970 | 0.9424 | 0.0576 | 0.3636 |
| A8 | 0.9455 | 0.8848 | 0.9303 | 0.0697 | 0.2924 |
| A9 | 0.9530 | 0.9121 | 0.9424 | 0.0576 | 0.2758 |

## Proposed policy versus comparators

- A8 minus A2: accuracy +0.0015, provisional coverage -0.0015, set size +0.0121, cost -0.3288; lower accuracy in 0/30 budget/scenario cells.
- A8 minus A4: accuracy +0.0000, provisional coverage +0.0061, set size +0.0121, cost -0.3848; lower accuracy in 0/30 budget/scenario cells.
- A8 minus A5: accuracy -0.0121, provisional coverage +0.0015, set size +0.0242, cost -2.7742; lower accuracy in 8/30 budget/scenario cells.
- A8 minus A6: accuracy +0.0000, provisional coverage +0.0000, set size +0.0000, cost -0.0924; lower accuracy in 0/30 budget/scenario cells.
- A8 minus A7: accuracy +0.0000, provisional coverage -0.0121, set size -0.0121, cost -0.0712; lower accuracy in 0/30 budget/scenario cells.

These averages are descriptive trade-offs. Lower costs or smaller sets do not establish superiority when true crops are excluded more often. A9 knows labels and realized future measurements and is an isolated optimistic reference, not a deployable policy.

## Declared mechanics and limitations

- Primary M8/global/unscaled uses 90% nominal provisional sets; 95%, M4/M7 and Mondrian are retained as limited sensitivities. Temperature sensitivity is disabled by predeclaration after its poor E5 results; the engine accepts an optional scaler.
- The global threshold is fixed within each episode. Mixture calibration spans all 16 weather-plus-soil masks with one score per calibration record. It does not calibrate the adaptive trajectory or every mask separately. Balanced mask quotas and prior development reuse further qualify exchangeability.
- Synthetic noisy measurements use 0.1 fitting-standard-deviation errors in initial and purchased measurements. The same latent record and pre-drawn future realization are shared across policies and action orders. Shifted sensitivity adds 2 C before corruption and keeps the original crop label; this is not a field counterfactual validation. There is no automatic replacement of a noisy reading with a clean one.
- A/B costs are (1,1,1,1) and (4,3,3,1). C adds an NPK bundle at cost 7, plus pH at 1. Overlap costs equal 7 times the sum of individual costs of newly revealed NPK features divided by 10. Already observed features are never purchased or charged again. All 16 exact subsets remain reachable via individual actions. A discounted full C acquisition costs 8. No rupee or field-savings claim is made.
- The conditional sampler uses Gaussian mixture posterior weights, noisy-observation covariance and future measurement variance, joint bundle draws, symmetry correction and controlled Cholesky jitter. M4/M7 are explicit noise-ignorant baselines in both posterior and conditional sampler. M8 includes assumed variance, matched to the simulated sensor specification. Predictive distributions can be misspecified under MNAR or other shifts.
- All adaptive policies use the same development-screened confidence threshold and budget rules. Empty sets cannot trigger confidence or singleton success. A6/A8 share model, sampler, MC count, draws, costs, safeguards and stopping implementation. Both may stop for no positive expected utility according to their own objective. A7 omits cost normalization. Entropy uses natural logs and an empty-set loss of log(22)+1; set loss uses 23 for empty and otherwise cardinality.
- Singleton stopping is disabled in the primary configuration, but guarded cardinality has minimum nonempty loss 1. Therefore A8 can still stop at a singleton through no-positive-utility even below the confidence cutoff. This objective does not optimize correctness within singleton states. Counts are saved in empty_and_singleton_failures.csv.
- A0 buys all measurements only when affordable, otherwise buys none and records full_unaffordable. A1 always buys none. A5 completes its development-selected exact subset without adaptive confidence/utility stopping. A9 completes its privileged plan. These exceptions prevent silently redefining the baselines.
- A9 is optimistic for its declared correctness/inclusion and cost objective, not an upper bound on every individual metric. If no correct included set is achievable, its tie order can prefer a cheap abstention over an expensive correct point with an empty set.
- Static subsets maximize selection accuracy, then macro F1, then minimize guarded set loss and cost with deterministic subset ties. Confidence cutoffs require at least 20 selection records and 95% observed selection accuracy; this is a development screen, not an individual guarantee.
- MC sensitivity uses nested common draws at 32/64/100/128/256 samples and compares decisions, including STOP, with the 256 reference. That reference is not exact expected utility. Repeated seeds are not new agricultural datasets. Reported cold MC decision timings avoid giving A8 an artificial speed advantage from A6 warming the shared candidate cache.
- Global versus Mondrian action and threshold transitions are retained. Moving between groups can abruptly alter thresholds and utilities. G1 has no support in the weather-plus-soil mixture and uses the existing full-label fallback for all-missing initial sensitivities.

## Prompt 08 candidate freeze

candidate_freeze.json records pre-pilot choices, threshold/model/source hashes, static selections, costs and stopping rules. It is a candidate declaration, not authorization to evaluate final data. Retain M8/global/unscaled as the prespecified candidate, A6 entropy and A5 static as strong controls, and M4/M7/Mondrian as ablations even when they beat A8. Freeze any final policy and scenario decisions before Prompt 08 terminal-output calibration. Each policy/budget/stopping/condition needs appropriate independent terminal calibration. Final thresholds must not influence acquisition decisions.

The implementation is ready for final integrated experimental validation. Intermediate prediction sets and pilot coverage remain provisional. No individual-farm or arbitrary-shift coverage guarantee is claimed. No final calibration, locked-test predictions, final E6/E7 studies or dashboard work occurred.