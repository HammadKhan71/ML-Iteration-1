# Phase 2 experimental protocol

## Data access by stage

| Partition | Records | Authorized purpose |
| --- | --- | --- |
| Fitting | 990 | Train estimators, fit preprocessing and tune with internal CV |
| Development | 242 | Debug comparisons, provisional calibration, acquisition policy selection |
| Final calibration | 528 | Calibrate terminal outputs after models and policies are frozen |
| Locked test | 440 | Final evaluation in Prompt 08 after decisions are frozen |

Prompts 01, 04 and 06 use development records for predictive evaluation. Global provenance, schema, class counts, split validation and duplicate checks may inspect the source for integrity. Model selection and predictive plots must use fitting/development partitions. Phase 1 reported test metrics are historical references.

Prompt 06 must split development data into provisional calibration and evaluation portions, or use properly separated cross-fitting. Acquisition tuning on these data is allowed because final calibration remains independent. Record development reuse and its possible selection optimism. The 528 final calibration rows remain reserved until freezing.

Before Prompt 08, save a freeze manifest with dataset/split hashes, code revision or source hashes, resolved hyperparameters, preprocessing, policies, candidate actions, budgets, costs, stopping rules, random seeds, scenario grid, nominal coverage levels, metrics and analysis plan. Final calibration operates on the terminal outputs of each frozen policy/budget/condition. The final calibrated threshold must never feed back into the acquisition policy. Apply identical frozen procedures to calibration and test records. Record every final-test execution and any subsequent revisions. A revision motivated by final-test findings requires disclosure as exploratory work.

## Acquisition comparisons

Weather features are initially available. Enumerate all 16 fixed subsets of N, P, K and pH, including the empty subset. Evaluate each on development data, record its feasible acquisition cost, and select the best static subset separately for each budget using a declared development objective and deterministic ties. Freeze selections before final calibration and testing. Under bundled actions, derive actual reachable subsets and costs from the action model and identify infeasible subsets.

The proposed conformal-set objective and entropy objective must share the classifier, conditional sampler, Monte Carlo count, random-number scheme, candidate actions, costs, budget, empty-set safeguards, stopping rules and tie-breaking. Define common stopping rules in the development stage and reuse them. Record every setting so the objective is the primary difference.

## Reliability interpretation

Conformal marginal coverage is a population statement under its assumptions. It does not ensure correctness for each individual farm. Arbitrary distribution shift has no automatic coverage guarantee. Intermediate acquisition sets are provisional decision aids. Final claims require independent calibration of the frozen terminal procedure and appropriate exchangeability.

The fixed class quotas in this stratified benchmark must be considered when interpreting standard exchangeability arguments. Report empirical benchmark coverage and per-class/group support, document the sampling scheme, and qualify any theoretical claim that has not been justified for that scheme. Matched synthetic corruption alone does not establish field reliability. Mondrian coverage requires the relevant within-group assumptions and enough calibration support.

## Research outcomes

Retain negative and inconclusive results. Report full-covariance versus diagonal likelihood and the proposed acquisition objective versus entropy even when the proposed method loses. Quantitative targets are hypotheses. Keep measured results distinct from simulated costs and illustrative examples.

## Persistent handoff

After every prompt, update `IMPLEMENTATION_STATUS.md` with status, files created or modified, verification commands and outcomes, measured results and their evaluation partition, blockers, design decisions and the next action. A prompt with unverified data-dependent work remains partial or blocked. Preserve earlier verification history and date subsequent changes.

## Colab execution

Use notebooks for expensive repeated runs and save results with manifests that identify inputs and splits. Verify Python, packages, CPU/GPU availability and a smoke cell before launching experiments. The current NumPy/SciPy/scikit-learn implementation executes on CPU. GPU acceleration requires an explicitly implemented and numerically validated backend. An allocated GPU alone does not accelerate these routines. Record execution time and hardware for comparisons.
