# Cost-Aware Crop Recommendation with Robust Generative Models and Conformal Measurement Acquisition

ML Research Team | Phase 2 benchmark study | 5 December 2026



## Abstract


Crop recommendation benchmarks can be nearly saturated when all inputs are available, while practical decisions must often tolerate missing or noisy measurements. We study a seven-feature, 22-class crop benchmark using three connected components: Gaussian classification with missing-feature marginalization and measurement-noise likelihoods; split and observation-count Mondrian conformal prediction; and cost-aware sequential measurement acquisition driven by guarded prediction-set cardinality.


Models are fitted on 990 records. Development uses 242 records; final Phase 2 calibration and testing use separate 528- and 440-record partitions after a recorded freeze. Under the declared positive-noise conditions, the noise-aware model achieves macro F1 0.9213 versus 0.8171 for the diagonal model. At 95% nominal coverage over matched conditions, global noise-aware sets average 2.477 labels with 95.73% empirical coverage, compared with 3.441 labels and 95.81% for the diagonal model.


In the primary noisy acquisition comparison, the proposed policy achieves 90.00% point accuracy at mean synthetic cost 0.354. Entropy acquisition achieves 96.14% at cost 1.086. The proposed policy improves accuracy over no acquisition, but does not preserve entropy accuracy. The findings support explicit noise modeling and a cost-accuracy trade-off; they do not establish universal acquisition superiority or field reliability.



## 1. Introduction


A useful agricultural recommender should distinguish three questions: which crop is most plausible, how much ambiguity remains, and whether an additional measurement is worth its cost. A single high softmax-like posterior is insufficient evidence for a reliable recommendation under corrupt measurements. Conversely, requesting every soil test can ignore information already present in weather observations.


We connect robust probabilities, calibrated candidate sets and sequential acquisition in a reproducible CPU implementation. The work contributes an integrated empirical investigation rather than a claim that Gaussian conditioning, conformal calibration or cost-sensitive feature acquisition is individually new. We preserve negative results and isolate provisional decision sets from final terminal calibration.



## 2. Base paper and related work


Sawant et al. [1] describe an IoT-driven crop recommendation system combining environmental sensors, wireless transmission and machine-learning prediction. Their physical sensing architecture motivates measurement availability, but the present experiments are a tabular benchmark extension: we do not reproduce the hardware, validate wireless sensing, or establish agronomic outcomes. The Phase 1 enhanced Gaussian baseline already performs strongly on complete observations, motivating a focus on information quality and acquisition.


Conformal prediction constructs prediction sets around a fixed scoring model and requires appropriate exchangeability for its standard marginal statement [2]. We use the simple label-probability score and finite-sample corrected threshold. Grouping by observed-feature count explores heterogeneous missing information; a count group is not an exact missingness-pattern guarantee.


Active feature acquisition chooses additional inputs at test time under a cost-performance objective. Shim et al. [3] jointly learn a classifier and a sequential feature-acquisition agent with variable-size set encoding. Li and Oliva [4] use generative surrogate models to support model-based acquisition. Our small tabular setting instead permits exact class-conditional Gaussian conditioning and joint Monte Carlo samples, followed by a myopic guarded conformal-set objective. We do not claim a new general active-acquisition paradigm.


Temperature scaling is a separate probability-calibration layer [5]. Its reported success on neural-network benchmarks is not a guarantee for these Gaussian models. Development sensitivity experiments here worsened average probability quality, so unscaled probabilities were frozen as primary. Probability calibration is not a prerequisite for ordinary split-conformal validity.



## Research questions


H1 asks whether correlation and measurement-noise likelihoods improve robustness beyond diagonal marginalization. H2 asks whether matched conformal sets attain benchmark coverage consistent with their targets while remaining efficient. H3 asks whether cost-normalized conformal acquisition improves the trade-off against no acquisition, entropy, random ordering and static subsets. Each hypothesis receives a mixed assessment; the three questions must not be merged into a blanket positive result.


The scope is deliberately limited: one public crop benchmark, synthetic corruption and relative acquisition costs. Satellite-derived measurements, actual test prices, crop yield and deployment in Pakistan are future validation tasks. No geographical or monetary saving is inferred from the benchmark.



## 3. Robust generative classification


The inputs are nitrogen, phosphorus, potassium, temperature, humidity, pH and rainfall. Fitting-only standardization puts Gaussian computations on stable scales; noise variances are converted consistently from original feature units. Each class has a prior, mean vector and covariance. For observed features S, the likelihood uses the corresponding mean and covariance submatrix, integrating the missing dimensions rather than imputing their unobserved values.


```text
p(y=c | x_S) proportional to
p(c) Normal(x_S; mu_c,S, Sigma_c,SS + D_S)
```


M4 uses a diagonal Gaussian covariance and exact marginalization. M7 uses full class covariance with shrinkage 0.50. M8 shares the same fitted covariance as M7 and adds the assumed independent measurement-noise variance D to the observed likelihood. M4 and M7 ignore assumed noise in both likelihood and predictive sampling; comparisons therefore distinguish both conditioning and observation uncertainty. All-missing posteriors reduce to the fitted class prior.


```text
Sigma_reg = (1-lambda) Sigma_MLE
          + lambda diag(Sigma_MLE)
lambda = 0.50 for M7/M8
```


Log likelihoods use Cholesky factorizations, stable solves and controlled jitter. Posterior normalization is performed in log space. Class order is fixed across model outputs, calibration metadata and set construction. Hidden measurements and true labels are not arguments to ordinary inference.


The wider robustness experiment includes the Phase 2 EGNB pipeline, median and KNN imputation baselines, a random forest and histogram gradient boosting. The manuscript highlights the requested five-row comparison. The EGNB pipeline already contains a fitting-only median adapter, so EGNB and the median baseline are identical saved procedures. Their duplicated rows are disclosed rather than treated as independent evidence.



## 3.1 Corruption assumptions


Synthetic mechanisms include MCAR, MAR, MNAR, structured masks, Gaussian measurement error and selected temperature, humidity and rainfall perturbations. The combined mechanism applies shift, noise and then masking. Corruption parameters come from fitting statistics where required. The original records remain the unit of agricultural observation; repeatedly corrupting a row does not create additional farms.



## 4. Conformal prediction sets


For a fixed model, calibration scores are one minus the probability assigned to each calibration record's true class. Let n be the calibration support and alpha the desired error level. The rank uses the finite-sample correction and the kth order statistic without interpolation. Threshold ties are included. When k exceeds n the threshold is infinite, producing the full label set.


```text
s_i = 1 - p(y_i | x_i)
k = ceil((n+1)(1-alpha))
C(x) = {c : 1-p(c | x) <= q_k}
```


The implementation supports 80%, 90%, 95% and 99% nominal targets, including empty, singleton, multiple-label and full-label sets. For n=528, the 95% rank is 503. Empty sets are retained and never replaced by an argmax crop. A singleton is a statement about a thresholded score, not a probability-one guarantee.


Mondrian calibration uses G1 for zero to two observations, G2 for three to four, and G3 for five to seven. Each group has its own support, rank, threshold and fallback metadata. The predeclared minimum support is 20. Insufficient support triggers full-label prediction; finite rank overflow can also force it. Such results are separated from ordinary supported group calibration.


Standard split conformal gives a marginal repeated-sampling statement under appropriate exchangeability, conditional on a fitting procedure independent of calibration. Fixed stratified class quotas in this benchmark qualify a direct iid interpretation. Neither global nor count-group calibration guarantees the correct crop for every individual farm, every exact mask, or an arbitrary distribution shift.



## 4.1 Adaptivity and terminal calibration


Intermediate acquisition sets are frozen development-calibrated decision aids. Each selected policy, budget, condition and stopping procedure induces a terminal prediction distribution. In final evaluation, that procedure first runs on the independent final calibration records. Its terminal scores define separate final thresholds; the identical frozen procedure then runs on test rows. Final thresholds cannot influence earlier acquisition choices, and no final-test outcome is used to retune a policy.


The dashboard preserves this distinction: its live controls operate only on development rows and provisional artifacts. Changing masks, noise or climate perturbations can mismatch the saved provisional calibration. Frozen final coverage is shown only for the recorded final configurations.



## 5. Conditional measurement prediction


Acquisition begins with temperature, humidity and rainfall. Nitrogen, phosphorus, potassium and pH remain hidden. The simulator holds latent reference readings, observed values, an observation mask, assumed observation noise, future measurement noise, remaining budget, acquired features and history as distinct state. Ordinary policies receive only an immutable public observation state; the true crop is retained by the evaluation harness.


For observed features S and candidate features J, a class-conditional Gaussian predicts prospective readings. Noisy observations enter the conditioning covariance, while future measurement variance is added when sampling the prospective observed outcome. The formulas below are evaluated using stable solves, not explicit matrix inversion.


```text
A = Sigma_SS + D_observed
mu_J|S = mu_J + Sigma_JS solve(A,x_S-mu_S)
V_J|S = Sigma_JJ
       - Sigma_JS solve(A,Sigma_SJ)
V_future = V_J|S + D_future
```


The sampler first draws a class from the current posterior and then draws candidate measurements jointly from that class's conditional distribution. Bundled NPK draws preserve modeled correlations. With no observations, sampling uses the prior-weighted class mixture. The diagonal baseline follows the equivalent diagonal conditional model. Numerical tests check analytic means, covariances, sample moments, future noise and posterior-weighted mixture sampling.


These are model-based predictive distributions. Informative missingness, non-Gaussian tails or incorrectly specified noise can make them poor approximations to the actual measurement process. Under a synthetic climate shift, the shifted reference is the episode's physical reference; measurement errors are drawn around it. No clean reading is silently substituted for a noisy physical measurement.



## 5.1 Monte Carlo objective


Each affordable action is evaluated using 100 prospective outcomes and batched model/set prediction. Expected post-acquisition guarded loss is compared with current loss. The development pilot compared sample counts 32, 64, 100, 128 and 256 before the final workload was frozen. Deterministic streams, stable action ties, common physical readings and shared Monte Carlo conventions control comparison variance.



## 6. Cost-aware acquisition policy


```text
L(C) = |C| if |C| > 0; otherwise 23
U(a) = [L(C_now)-E L(C_after a)] / cost(a)
```


With 22 crop classes, an empty set receives loss 23. Thus an empty prediction is never rewarded as lower uncertainty. A8 chooses the affordable action with maximum positive expected loss reduction per unit cost. A7 uses the same guarded reduction without dividing by cost. A6 instead uses expected entropy reduction per cost, with equivalent model, sampler, costs, budget, sample count and stopping rules.


| Schedule | N / P / K / pH | Bundle |

| --- | --- | --- |

| A | 1 / 1 / 1 / 1 | None |

| B | 4 / 3 / 3 / 1 | None |

| C | 4 / 3 / 3 / 1 | NPK = 7 |



Costs are synthetic relative units. For overlapping bundle actions, charge seven times the sum of individual costs of newly revealed NPK features divided by ten. Previously acquired features cannot be charged again. The full acquisition costs are 4, 11 and 8 for A, B and C. Budgets include zero, intermediate levels and the full price.


A0 acquires all soil measurements only when the full plan is affordable; otherwise it acquires none. A1 acquires nothing. A2 chooses randomly, A3 chooses the cheapest available action, A4 follows N/P/K/pH, and A5 follows a static subset selected on development data. All 16 soil subsets are enumerated under each declared cost constraint. A9 is an isolated privileged reference using the label and realized future readings. It is nondeployable and not a bound on every reported metric.


Adaptive stopping includes nonempty confidence of at least 0.8, exhausted budget, no affordable actions, all soil readings acquired or no positive expected utility. Explicit singleton stopping is off in the frozen primary procedure. Nevertheless, cardinality loss is already minimal at a singleton, so no-positive-utility stopping can occur before confidence is reached. Empty sets cannot count as successful confidence or singleton stops.


The loss is myopic and optimizes provisional ambiguity, not correctness directly. A final calibrated set may grow after independent terminal calibration. Mondrian acquisition can change thresholds as feature counts cross group boundaries. Both issues are preserved in traces and limit a naive interpretation that every measurement must shrink the final set.



## 7. Experimental protocol


| Role | Rows | Purpose |

| --- | --- | --- |

| Fitting | 990 | Fit estimators/preprocessing |

| Development | 242 | Selection, provisional sets, pilots |

| Final calibration | 528 | Frozen terminal calibration |

| Test | 440 | Frozen final evaluation |



The CSV contains 2,200 records, 22 classes and seven features. Its SHA-256 is 54a5a6e5408668e668667efc50de2fc867c1b875e0431b4f54dd331b0a109a4e. The verified split manifest fixes original row identities. Models use only fitting rows. Development was reused across implementation and exploratory studies, so development results are not untouched confirmation. Historical Phase 1 work inspected the original benchmark test partition; the Phase 2 final result must be described with that limitation.


Before final access, the freeze recorded dataset/split/model/source hashes, configurations, costs, actions, budgets, policies, stopping, seeds and analysis. The access log records reserved reads and prediction stages. No policy or numerical analysis source was revised after the freeze. Final reporting reads measured artifacts and does not repeat final evaluation to select favorable results.


Robustness uses ten seeds, 42 through 51, and 66 simulated conditions across nine classifiers, yielding 5,940 metric rows. The conformal reliability grid uses the same ten seeds, 24 matched and nine mismatched protocols, three Gaussian models, global/Mondrian thresholds and four targets, yielding 7,920 metric rows. A threshold uses one score per original calibration row for that seed/condition, never a pooled stack of repeated corruptions.


Acquisition uses seeds 42, 43 and 44. Primary experiments compare all ten policies under clean and noisy measurements with schedule B budgets 0, 1, 4, 7 and 11. Schedule A/C sensitivities and component ablations are deliberately smaller. The complete run includes 180,576 calibration and 150,480 test episodes. These are repeated procedure evaluations, not 331,056 independent agricultural cases.



## 7.1 Measurement comparability


Calibration and evaluation corruptions use independent deterministic streams from the same declared mechanism under matched protocols. Competing methods share generated inputs. In acquisition, future physical readings are drawn before policy decisions and remain consistent across policies. Policies cannot inspect them before purchase; the oracle is isolated. Equivalent stopping and cost conventions make the A6/A8 objective comparison interpretable.



## 8. Metrics and statistical analysis


Point accuracy and macro F1 evaluate classification. Set metrics include coverage with explicit numerators/denominators, coverage gap, mean/median cardinality, singleton accuracy/rate, empty/full-set rate, class and observation-group support, and abstention. The application abstains whenever set size differs from one; abstention is not synonymous with empty-set rate. Brier score, negative log-likelihood and expected calibration error assess probabilities.


Acquisition additionally reports cost, purchased-feature count, decision runtime, stopping reasons and deterministic traces. Smaller sets are not rewarded as evidence if coverage falls or empties increase. The oracle has its own privileged flag and no ordinary deployment coverage claim. All failed predictions remain in the row-level artifacts.


Uncertainty uses 1,000 paired bootstrap draws of original test records. All repeated seeds for a record remain together. Paired differences align the same record and corruption context across methods. This estimates uncertainty conditional on the fixed split and fitted final thresholds; calibration-sample variability is not resampled. Intervals are pointwise, not simultaneous guarantees across the entire scenario grid.


Holm-adjusted paired correctness and cost tests accompany selected contrasts. An inherited output-name ambiguity is explicitly disclosed: macro_f1_cluster_p is a Wilcoxon test of per-original-record mean correctness across seeds, using zsplit zero handling, not a direct macro F1 significance test. The macro F1 bootstrap intervals themselves are computed from resampled confusion counts. H3 accuracy_p uses default Wilcoxon zero handling; the two correctness p-values are not independent evidence.


A source-only review identified this naming issue during the frozen run before metric inspection. No numeric analysis or policy changed. Manuscript inference uses the correctly interpreted endpoints and genuine F1 intervals. A small observed shortfall below nominal coverage is not automatic proof of invalid conformal mathematics; finite evaluation variability and the experimental sampling assumptions must both be considered.



## 8.1 Runtime and implementation


The implementation runs locally on CPU using vectorized NumPy/SciPy calculations, stable Gaussian factorizations and cached public-state inference. No GPU backend is introduced. Classification/reliability took 618.98 seconds, acquisition 726.90 seconds and report generation 55.41 seconds, about 23.35 minutes combined excluding preparation, audits and tool waits. Cached runtimes are not cold-start or real sensor latency claims.


The complete prior research suite passed 131 tests before the freeze. Prompt 09 adds presentation integration checks without changing frozen numerical code. The React/Three.js dashboard uses the trained estimators and the saved artifacts; its illustrative terrain is not a measured satellite or farm simulation.



## 9. Robustness results: H1


| Model | Clean F1 | Missing F1 | Noise F1 |

| --- | --- | --- | --- |

| EGNB* | 0.9909 | 0.5682 | 0.8171 |

| Median* | 0.9909 | 0.5682 | 0.8171 |

| M4 diagonal | 0.9909 | 0.8386 | 0.8171 |

| M7 full | 0.9909 | 0.8381 | 0.8119 |

| M8 noise-aware | 0.9909 | 0.8381 | 0.9213 |



All listed models attain clean macro F1 0.9909. Exact marginalization materially improves missing-input behavior compared with the fitting-only median adapter. M4 averages 0.8386 under the selected missing conditions; full-covariance M7 and M8 average 0.8381. This does not support a consistent correlation-only gain. Across the broader condition differences, full covariance is positive in 14 and negative in 45 conditions; remaining conditions are tied.


Under the declared positive-noise levels, M8 reaches macro F1 0.9213 versus 0.8171 for M4 and 0.8119 for M7. M7 and M8 share fitted covariance parameters, so the noise-aware likelihood is the substantive distinction. These averages summarize the declared simulation grid rather than an estimated real-world noise-frequency distribution. Condition-specific comparisons and paired intervals remain available for a narrower claim.


![Figure 1. Frozen classification robustness from measured artifacts.](../results/final/figures/01_robust_classification.png)


H1 is mixed: missing-feature marginalization and explicit noise modeling are useful under their relevant corruptions, whereas covariance alone has no consistent advantage. Near-saturated clean performance should not be presented as additional evidence that a more complex model is superior.



## 10. Reliability results: H2


| Model/method | Coverage | Size | Empty |

| --- | --- | --- | --- |

| M4 Global | 95.81% | 3.441 | 1.37% |

| M4 Mondrian | 95.75% | 3.574 | 1.54% |

| M7 Global | 95.83% | 3.453 | 1.19% |

| M7 Mondrian | 95.76% | 3.583 | 1.39% |

| M8 Global | 95.73% | 2.477 | 1.23% |

| M8 Mondrian | 95.63% | 2.607 | 1.43% |



M8 global coverage is 95.73% with mean cardinality 2.477. M4 global is 95.81% with 3.441 labels. The mean set-size reduction is 28.03%, accompanied by a small decrease in average empirical coverage. M7 global gives 3.453 labels and 95.83% coverage, offering no aggregate efficiency benefit over M4. Empty-set rates remain visible rather than corrected after prediction.


Mondrian sets are larger on average: 2.607 for M8 versus 2.477 under global calibration. Its count-group thresholds do not create a general efficiency improvement. Group-specific support, conservative fallback and per-class results should be examined before describing reliability as uniform across information levels.


![Figure 2. Calibration mismatch changes coverage; these are synthetic perturbations.](../results/final/figures/08_calibration_mismatch.png)


Across matched 95% condition averages, empirical coverage ranges from 93.86% to 100%; no reported conditional interval lies entirely below the target. In the declared mismatch contrasts, average coverage decreases by 22.41 percentage points. H2 is mixed: matched benchmark coverage is broadly consistent with targets, but mismatch is consequential and arbitrary-shift validity is not established.



## 11. Acquisition results: H3


| Policy | Accuracy | Coverage | Size | Cost |

| --- | --- | --- | --- | --- |

| A0 | 98.86% | 95.53% | 0.958 | 11.000 |

| A1 | 85.08% | 95.83% | 1.403 | 0.000 |

| A2 | 95.76% | 96.29% | 1.030 | 1.617 |

| A3 | 95.83% | 96.67% | 1.039 | 1.224 |

| A4 | 95.68% | 96.29% | 1.033 | 2.078 |

| A5 | 96.97% | 95.00% | 0.964 | 7.000 |

| A6 | 96.14% | 96.97% | 1.031 | 1.086 |

| A7 | 91.52% | 96.06% | 1.176 | 0.548 |

| A8 | 90.00% | 96.06% | 1.220 | 0.354 |



At the full budget, A0 genuinely acquires all four soil features and reaches 98.86% accuracy at cost 11. A1 uses only initial weather and reaches 85.08% at zero cost. Static A5 reaches 96.97% at cost 7. Entropy A6 reaches 96.14% at cost 1.086; random and cheapest-first are also strong alternatives. The proposed A8 reaches 90.00% at cost 0.354, a different operating point rather than dominance.


Compared with no acquisition, A8 improves accuracy by 4.92 percentage points (paired 95% interval 3.48 to 6.52) and reduces mean final set size by 0.183 (reduction interval 0.154 to 0.214). It therefore provides information beyond the initial weather baseline, but its low average cost partly reflects stopping without purchase. The no-acquisition comparator is essential for interpreting this behavior.


Compared with entropy, A8 costs 0.732 less (95% reduction interval 0.639 to 0.849) but loses 6.14 percentage points in accuracy (loss interval 4.62 to 7.80). Its final sets are 0.189 labels larger and its coverage is 0.91 percentage points lower. These results contradict an equal-accuracy efficiency claim from the earlier 22-record pilot. The frozen policy is retained, and H3 is assessed as mixed.



## 11.1 Frontiers and failure behavior


![Figure 3. Measured accuracy-cost operating points over frozen budgets. Lines connect budget settings, not a continuous optimization guarantee.](../results/final/figures/09_accuracy_cost.png)


Coverage alone can obscure a weak point predictor: independent terminal calibration can expand the candidate set around a lower-accuracy policy. A8 terminal coverage of 96.06% is compatible with point accuracy of 90.00%, because a multi-label set may contain the true crop even when its highest posterior crop is wrong. These metrics answer different questions and are reported jointly.


Mean set size below one for A0 and A5 is caused by empty sets, not uniquely confident recommendations. Their primary empty rates are 4.24% and 3.64%, respectively. A8 and A6 have no empty final sets in this particular noisy full-budget cell, but empty sets occur elsewhere and remain in the artifacts. Application abstention includes multi-label outputs as well as empties.


The provisional objective can stop when singleton cardinality cannot improve. A wrong singleton can therefore terminate acquisition even when an additional feature would improve the point prediction. Final calibration does not repair this decision mechanism retrospectively. A possible future risk-aware objective must be developed on new development evidence and evaluated under a new freeze, not chosen from these final-test outcomes.


Cost-sensitive results are specific to the declared schedule. A bundled test can alter both affordable routes and useful joint outcomes. A fixed budget comparison, a mean-cost comparison and a point on a Pareto frontier are not interchangeable. The saved frontier file retains nondominated configurations and exact ties, enabling transparent comparisons without cherry-picking a single cost metric.



## 12. Ablations and negative findings


| Objective/model | Accuracy | Coverage | Cost |

| --- | --- | --- | --- |

| M8/global | 90.00% | 96.06% | 0.339 |

| M4/global | 83.94% | 95.53% | 0.095 |

| M7/global | 85.30% | 96.06% | 0.186 |

| M8/mondrian | 87.80% | 95.76% | 0.194 |



Component ablations retain M4 diagonal, M7 full covariance and M8 Mondrian acquisition against M8 global. Their purpose is to test which part of the integrated procedure changes the operating point, not to retroactively select a winner. A model with smaller average conformal sets under static corruption need not induce the best acquisition choices when used inside a sequential objective.


Global versus Mondrian acquisition also changes the objective threshold as observation groups change. A fall in cardinality can reflect a threshold transition as well as improved posterior information. Threshold identifiers and group transitions are retained so these mechanisms can be separated. Sparse-group fallback can produce a full label set with no useful fine-grained ranking of candidate actions.


Development temperature scaling worsened average probability quality. It was not selected as a primary final policy. This is a negative sensitivity result rather than evidence against temperature scaling in all models. Likewise, full covariance alone is not consistently useful here, plausibly because feature dependence is weak in the original benchmark. A causal explanation would need broader datasets and controlled analyses.


The data are easy under complete clean observation and harder under simulated information loss. Consequently, a weather-only baseline can already explain much of acquisition performance. Near-zero cost is not sufficient evidence of successful acquisition. A8 must be judged against A1, actual purchased-feature frequency, point errors, final set size and cost together.


All three hypotheses remain mixed. Negative and inconclusive comparisons, poorly supported groups, wrong singletons and zero-purchase episodes are retained. A manuscript should not present the proposed acronym or additional complexity as proof of improvement. The strongest supported conclusion is explicit noise modeling plus an auditable, qualified acquisition trade-off.



## 13. Threats to validity and scope


External validity is limited by a single public tabular benchmark with no demonstrated geographic sampling, farm-level clustering, seasonality or actual sensor-cost records. The 22 crop labels are recommendation classes in this dataset, not evidence that the recommended crop maximizes yield, income or ecological suitability for a real farmer. Data provenance and agronomic measurement conventions need independent investigation before deployment.


Historical Phase 1 inspection means the test set is not completely novel to the overall research project. Phase 2 partition roles and the later freeze protect the recorded calibration/policy procedure, but cannot erase earlier exposure. Development reuse may also create selection optimism. Both limitations are disclosed prominently rather than hidden in a supplementary note.


Fixed stratified quotas constrain standard exchangeability reasoning. Within-group Mondrian validity still needs suitable group-level assumptions. Synthetic climate perturbations are numerical stress tests; they are not a model of a future climate distribution and do not demonstrate adaptation. Calibration mismatch can cause substantial coverage loss. There is no guarantee for each farm or arbitrary distribution change.


Gaussian conditional sampling is sensitive to model misspecification, informative missingness and unknown noise variance. Independent Gaussian errors are convenient simulations, not a validated sensor model. Prospective joint measurements are sampled from the fitted mixture and may be implausible under field constraints. The simulator is useful for controlled comparisons, but it is not a substitute for a physical acquisition study.


Statistical intervals are conditional on fitted thresholds and a fixed split. Calibration variability, data-source uncertainty and simultaneous selection across many comparisons are not fully represented. Repeated seeds measure corruption variability for the same original records. Wilcoxon correctness/cost tests and F1 bootstrap intervals have distinct endpoint meanings, including the documented legacy column label.



## 14. Conclusion


The framework implements all three components with mathematical tests, protected data roles and independent final terminal calibration. Explicit measurement-noise likelihoods improve robustness and reduce average matched conformal-set cardinality. The proposed cost-normalized objective finds a low-cost operating point and improves on no acquisition, but loses accuracy to entropy acquisition. Future work should validate on new farms and seasons, evaluate realistic costs and noise, and improve risk-aware stopping before making deployment claims.



## Appendix A. Reproducibility and demonstration


The repository keeps Phase 1 implementation and outputs unchanged. Phase 2 source, configurations, split manifests, tests and results are under phase2/. The final freeze is results/final/freeze_manifest.json with a SHA-256 marker and chronological access_log.jsonl. Verification checks all 67 frozen inputs; adding a presentation layer does not modify those files. Original record IDs accompany saved outcomes and traces.


The canonical dataset source is the Crop Recommendation Dataset [6]. Place the exact CSV at phase2/data/Crop_recommendation.csv and verify its checksum before using saved row indices. Install the root and Phase 2 requirements. Prompt-specific configurations define the original execution sequence; rerunning final evaluation is not necessary merely to view the dashboard. Reproducing an entire fresh experiment requires the fitted model and every earlier-stage artifact or execution of Prompts 01 through 07.


```text
python -m pip install -r phase2/dashboard/requirements.txt
python -m pytest phase2/tests -q
python -m phase2.manuscript.build
python -m phase2.dashboard.prepare
python phase2/dashboard/launcher.py
```


Frontend source is React with a locally bundled Three.js scene. The exact dependency versions and official cached tarball integrities are recorded in frontend/package-lock.json. From that folder, npm ci --offline restores the vendored packages and bun run build generates static assets. The Windows package is built with PyInstaller using dashboard/Terra.spec; its one-file executable embeds the Python runtime, trained models, measured presentation artifacts and only fitting/development raw rows. Final raw calibration/test rows are not packaged.


For the demo, begin with the measured overview, compare identical corrupt inputs in the robustness lab, inspect inclusive score thresholds in the conformal center, then run a development acquisition episode and replay its decisions. Finish with frozen final comparisons and the audit tab. Label every live set provisional. The illustrative 3D crop field and animations communicate state; they are not measured land cover or satellite data.


The local server binds loopback only and uses a per-launch token plus same-origin checks for live POST requests. The Close dashboard control stops the server. The executable requires no external Python or Node installation after packaging; extraction on first launch can take time. No code signing or real-farm deployment certification is claimed. Reduced motion and a WebGL fallback preserve research controls on modest hardware.



## References


[1] N. R. Sawant, A. Kumar, S. Pant and K. Kotecha. An IoT-driven machine learning system for real-time smart crop recommendation and optimization in precision agriculture. Discover Artificial Intelligence 6, 194 (2026). doi:10.1007/s44163-026-00896-y. Base paper inspected from the repository PDF.


[2] A. N. Angelopoulos and S. Bates. A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification. arXiv:2107.07511, revised 2022. https://arxiv.org/abs/2107.07511


[3] H. Shim, S. J. Hwang and E. Yang. Joint Active Feature Acquisition and Classification with Variable-Size Set Encoding. NeurIPS 31 (2018). https://proceedings.neurips.cc/paper/2018/hash/e5841df2166dd424a57127423d276bbe-Abstract.html


[4] Y. Li and J. Oliva. Active Feature Acquisition with Generative Surrogate Models. ICML, PMLR 139:6450-6459 (2021). https://proceedings.mlr.press/v139/li21p.html


[5] C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger. On Calibration of Modern Neural Networks. ICML, PMLR 70:1321-1330 (2017). https://proceedings.mlr.press/v70/guo17a.html


[6] Atharva Ingle. Crop Recommendation Dataset. Kaggle dataset distribution. https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset. The distribution URL does not establish the original field sampling process.


[7] ML Research Team. Frozen Phase 2 experimental artifacts, configuration, split manifest and access log. Repository phase2/results/final/, 5 December 2026. Freeze SHA-256: d079b6db88d8a835a477a399928cff0f8342c3d1114e5d034a46ecf78b75045c.



## Artifact-to-claim mapping


Table A maps directly to Table_A_robust_classification.csv; Table B to Table_B_conformal_reliability.csv; Table C to Table_C_adaptive_acquisition.csv; Table D to final_ablation_table.csv. The reported paired acquisition intervals are in H3_paired_acquisition.csv. Mismatch and hypothesis statements are in hypothesis_assessment.json. Figure panels reuse the frozen measured PNGs without new synthetic data.


dashboard/artifacts/claim_verification.json records exact numeric endpoints derived from those tables. STATISTICAL_ENDPOINT_NOTES.md supplies the required interpretation of legacy p-value columns. The presentation verification and complete test report accompany the final handoff. These sources make the research claims reviewable without relying on the dashboard animation.
