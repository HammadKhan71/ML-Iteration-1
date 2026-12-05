# E5 development reliability findings

Exploratory evaluation on a fixed stratified 121/121 development split. Existing models use 990 fitting records. Temperatures use clean 3-fold OOF fitting predictions. No final calibration or test records were used.

## 95% nominal coverage: matched-condition overview

Equal-weight averages across 24 declared synthetic conditions and ten seeds. These rates reuse the same 121 original evaluation records; conditions and seeds are not independent agricultural samples.

| Model | Method | Coverage | Mean size | Empty rate |
| --- | --- | ---: | ---: | ---: |
| M4_GNB_marginal | global | 0.9662 | 3.4515 | 0.0120 |
| M4_GNB_marginal | mondrian | 0.9685 | 3.8004 | 0.0103 |
| M7_full_marginal | global | 0.9678 | 3.4640 | 0.0105 |
| M7_full_marginal | mondrian | 0.9695 | 3.7943 | 0.0096 |
| M8_noise_aware | global | 0.9656 | 2.4600 | 0.0115 |
| M8_noise_aware | mondrian | 0.9674 | 2.7489 | 0.0105 |

## Hypotheses

- H2a: **mixed**. {"matched_configurations": 144, "intervals_containing_nominal": 95, "intervals_entirely_below_nominal": 0, "coverage_range": [0.8512396694214877, 1.0]}
- H2b: **mixed**. {"mean_coverage_difference": 0.036488855497119964, "mean_set_size_difference": 1.1999248685199098, "supported_group_configurations": 198, "mean_supported_group_range_difference": -0.07754577200455906, "paired_supported_multigroup_conditions": 30}
- H2c: **mixed**. {"comparable_coverage_pairs": 92, "smaller_set_pairs": 27, "larger_set_pairs": 55, "mean_set_difference_comparable": -0.04113366870283867}
- H2d: **supportive**. {"mean_mismatched_minus_matched_coverage": -0.2708754208754209, "degraded_pairs": 51, "intervals_below_zero": 51}

## Common confusing crop pairs (90%, unscaled)

| Model | Actual crop | Incorrect top crop | Repeated-example count |
| --- | --- | --- | ---: |
| M7_full_marginal | muskmelon | watermelon | 278 |
| M4_GNB_marginal | rice | jute | 265 |
| M7_full_marginal | mungbean | mothbeans | 261 |
| M4_GNB_marginal | muskmelon | watermelon | 250 |
| M8_noise_aware | muskmelon | watermelon | 228 |
| M7_full_marginal | rice | jute | 226 |

## Probability scaling sensitivity

Equal-weight descriptive averages over the declared matched/mismatched protocol at 90%, global conformal. The same evaluation condition can appear under multiple calibration conditions.

| Model | Scaling | NLL | Brier | ECE | Coverage | Mean size |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M4_GNB_marginal | temperature | 1.7219 | 0.2649 | 0.0963 | 0.8384 | 2.5013 |
| M4_GNB_marginal | unscaled | 1.3286 | 0.2557 | 0.0896 | 0.8363 | 2.4552 |
| M7_full_marginal | temperature | 1.6781 | 0.2656 | 0.0965 | 0.8431 | 2.5011 |
| M7_full_marginal | unscaled | 1.3818 | 0.2594 | 0.0918 | 0.8414 | 2.4645 |
| M8_noise_aware | temperature | 0.5727 | 0.1959 | 0.0566 | 0.8231 | 1.7815 |
| M8_noise_aware | unscaled | 0.4891 | 0.1914 | 0.0504 | 0.8212 | 1.7436 |

## Uncertainty and assumptions

Coverage/size, singleton accuracy, empty/full/abstention intervals and paired method differences use 1,000 bootstrap draws of original evaluation record IDs, retaining all ten seed outcomes for each ID. They are conditional on the fitted provisional thresholds and fixed development split. They do not resample calibration records or include calibration-sample variability. Intervals are descriptive pointwise 95% intervals without simultaneous multiplicity guarantees. No aggregate significance claim follows from scanning many conditions.

Matching calibration/evaluation corruption mechanisms is necessary here but does not prove exchangeability. Stratification fixes class quotas, development records were examined previously, and class/group supports are small. Standard conformal statements require appropriate exchangeability. They do not guarantee each farm, each exact missingness mask or arbitrary distribution shift. All climate perturbations are synthetic.

Mondrian group results separately report original calibration support, evaluation counts, ranks and fallbacks. Minimum support remains 20. A 99% group with fewer than 99 calibration records has rank overflow and returns every crop; full sets can also occur with a finite threshold. The 121-row global calibration can support a finite 99% threshold (rank 121). Empty sets are preserved. Abstention means any size other than one.

## Failure investigation

See failure_summary.csv for every configuration; representative_failures.csv.gz retains sets and threshold IDs. failure_crop_pairs.csv counts incorrect top-label confusions among excluded examples at 90%, unscaled. per_crop_summary.csv identifies low-coverage crops with actual support. Low true-class probabilities in saved posteriors indicate classifier difficulty; differences between matched and mismatched thresholds on identical evaluation inputs isolate calibration-condition sensitivity. Completely missing inputs lose measurement information. Conservative fallbacks and large/full sets flag insufficient group support or weak probability separation. These are diagnostic associations, not causal field validation.

## Acquisition handoff (Prompt 07 not implemented)

Carry M4/global/unscaled as a simple comparison reference and M8/global/unscaled as a noise-aware candidate when assumed measurement variance is available. Retain M7 and Mondrian as ablations. These are exploration candidates, not a declaration of final superiority. Keep temperature scaling optional; temperatures are clean-OOF fitted and are not optimized for corrupted conditions or selected from favorable evaluation outcomes.

Reusable interfaces are model.predict_proba, ConformalPredictor.predict_sets, set_sizes and thresholds_for. Saved provisional/ weather-only 90% artifacts are reproducible seed-42 examples, not finalized acquisition policies. The set-size objective can incorrectly prefer an empty set; Prompt 07 needs a common empty-set safeguard, identical stopping rules and matched entropy controls. A new measurement can change the probability vector and Mondrian group, abruptly changing its threshold or disabling a full-label fallback. Set size is not guaranteed to shrink monotonically. Candidate-input distributions also differ from a fixed weather-only calibration condition; frozen terminal policies require independent calibration at Prompt 08. Final thresholds must never feed back into acquisition selection.

The conformal interfaces are ready for acquisition experiments with these safeguards. Final conformal reliability remains unestablished. No acquisition, integrated evaluation or final calibration was run.