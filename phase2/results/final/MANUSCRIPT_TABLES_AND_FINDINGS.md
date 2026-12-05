# Final experimental evidence: Tables Aâ€“C

All values are computed from the frozen evaluation on 440 locked-test records after independent calibration on 528 records. The same original rows are reused over synthetic conditions and seeds. Phase 1 previously inspected this test split; these are final Phase 2 benchmark results, not a fresh field validation.

## Table A â€” Robust classification

Clean is the uncorrupted test set. Missing-input F1 equally averages 21 positive MCAR/MAR/MNAR settings and seven structured masks, including no observations. Noisy-input F1 averages five positive matched Gaussian-noise levels. Ten corruption seeds; macro F1.

| Model | Clean F1 | Missing-input F1 | Noisy-input F1 |
| --- | ---: | ---: | ---: |
| Phase2_EGNB | 0.9909 | 0.5682 | 0.8171 |
| M2_EGNB_median | 0.9909 | 0.5682 | 0.8171 |
| M4_GNB_marginal | 0.9909 | 0.8386 | 0.8171 |
| M7_full_marginal | 0.9909 | 0.8381 | 0.8119 |
| M8_noise_aware | 0.9909 | 0.8381 | 0.9213 |

Phase 2 EGNB uses a fitting-only median adapter under missing inputs. Its saved pipeline is identical to M2; the duplicated row is a transparent reference, not an independent method.

## Table B â€” Conformal reliability

95% nominal coverage, unscaled probabilities, equal-weight mean over 24 matched conditions and ten seeds. Each threshold uses one score per original calibration record, without pooling seeds.

| Method | Target | Final coverage | Mean set size | Empty rate |
| --- | ---: | ---: | ---: | ---: |
| M4_GNB_marginal + global | 95% | 0.9581 | 3.4411 | 0.0137 |
| M4_GNB_marginal + mondrian | 95% | 0.9575 | 3.5743 | 0.0154 |
| M7_full_marginal + global | 95% | 0.9583 | 3.4530 | 0.0119 |
| M7_full_marginal + mondrian | 95% | 0.9576 | 3.5827 | 0.0139 |
| M8_noise_aware + global | 95% | 0.9573 | 2.4766 | 0.0123 |
| M8_noise_aware + mondrian | 95% | 0.9563 | 2.6070 | 0.0143 |

## Table C â€” Adaptive measurement acquisition

Noisy measurements (0.1 fitting SD), relative-cost schedule B, identical full budget 11 for all policies, three seeds and 440 original test records. M8/global provisional 90% objectives; independent final global 95% terminal sets. The full budget ensures A0 genuinely buys every soil measurement. Oracle is reported separately.

| Policy | Accuracy | Final coverage | Mean set size | Mean cost |
| --- | ---: | ---: | ---: | ---: |
| Full acquisition | 0.9886 | 0.9553 | 0.9576 | 11.0000 |
| No acquisition | 0.8508 | 0.9583 | 1.4030 | 0.0000 |
| Random | 0.9576 | 0.9629 | 1.0295 | 1.6174 |
| Cheapest first | 0.9583 | 0.9667 | 1.0386 | 1.2242 |
| Fixed order | 0.9568 | 0.9629 | 1.0326 | 2.0780 |
| Static subset | 0.9697 | 0.9500 | 0.9636 | 7.0000 |
| Entropy | 0.9614 | 0.9697 | 1.0311 | 1.0856 |
| Unweighted conformal | 0.9152 | 0.9606 | 1.1758 | 0.5485 |
| Proposed A8 | 0.9000 | 0.9606 | 1.2197 | 0.3538 |

## Interpretation and safeguards

- Decisions, source/model/split hashes, costs, budgets, seeds and analysis were frozen before reserved access. Every acquisition procedure was calibrated on its own terminal outputs. Final thresholds never influenced acquisition.
- Accuracyâ€“cost and coverageâ€“cost frontiers, ablations and paired differences are saved alongside these tables. Bootstrap intervals keep all corruption seeds of each original test row together and are conditional on fitted thresholds. They do not include calibration-sample variability or justify simultaneous coverage guarantees across all conditions.
- The no-acquisition baseline is central: low A8 cost may reflect already-informative weather features or stopping, not useful acquisition. A8 versus A1, A6 and A5 comparisons include accuracy, macro F1, coverage, set size and cost; empty sets remain failures/abstentions.
- Intermediate cardinality loss cannot improve below one, so singleton no-positive-utility stops can occur before confidence is met. Independent terminal calibration may enlarge sets after those decisions; no retrospective policy adjustment was made.
- All costs are synthetic relative units. Matching synthetic corruptions does not prove field reliability. Fixed stratified class quotas, historical test inspection, Gaussian/noise misspecification and distribution shifts qualify theoretical conformal claims. There is no guarantee for each individual farm or arbitrary shift.
- A9 uses privileged labels/realized future readings and is an optimistic nondeployable reference. No ordinary conformal validity claim is attached to it.

## H1â€“H3 assessments

- H1: **mixed**. Condition-specific F1 intervals and Holm-adjusted comparisons in H1_paired_classification.csv; no universal covariance claim.
- H2: **mixed**. Per-condition final coverage and efficiency, group counts and mismatch contrasts retained. Conditional bootstrap does not include calibration variability.
- H3: **mixed**. A8 must demonstrate benefits beyond initial weather information. Point accuracy, independent final coverage, cost and uncertainty are reported jointly; no zero-cost-baseline superiority assumed.
Statistical endpoint interpretation: see [STATISTICAL_ENDPOINT_NOTES.md](STATISTICAL_ENDPOINT_NOTES.md). The legacy macro_f1_cluster_p column tests paired record correctness, not macro F1 significance; use the genuine F1 bootstrap intervals for F1 claims. Final integrity checks are in verification.json.
