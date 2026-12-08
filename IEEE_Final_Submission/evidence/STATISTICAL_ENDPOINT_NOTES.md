# Statistical endpoint notation

Source-only review during the frozen run, before inspection of final metric values, identified an inherited reporting-name ambiguity. No policy, calibration rule, test outcome or numerical analysis procedure was changed.

- Macro F1 point differences and their record-cluster bootstrap intervals in `H1_paired_classification.csv` and `H3_paired_acquisition.csv` are genuine macro F1 calculations from resampled confusion-matrix counts.
- The legacy column `macro_f1_cluster_p` comes from `_paired_bootstrap_for_comparison` in `e04_robustness.py`. It is a two-sided Wilcoxon test of the **per-original-record mean correctness across seeds**, using `zero_method="zsplit"`. It is not a direct significance test of macro F1. Its Holm-adjusted derivative has the same endpoint interpretation.
- H3 `accuracy_p` uses the same original-record correctness endpoint with SciPy's default Wilcoxon zero handling (`wilcox`). `cost_p` tests paired record-mean acquisition costs. These are not independent replications of evidence.
- Use the macro F1 bootstrap interval for the macro F1 endpoint, and explicitly describe Wilcoxon p-values as paired correctness/cost tests. Do not cite the legacy p-value column as proof of macro F1 significance.
- All intervals are pointwise, conditional on fitted final thresholds and the fixed split. Calibration-sample variability is not resampled. Fixed class quotas, historical Phase 1 test inspection and repeated synthetic conditions qualify generalization claims.

The frozen source remains unchanged; this note clarifies how its output columns must be interpreted in the manuscript.
