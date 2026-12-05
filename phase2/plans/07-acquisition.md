# Prompt 07 — Implement cost-aware adaptive acquisition

Implement this subplan in the existing ML-Iteration-1 checkout. Read [the prompt index](./README.md) first. Preserve the Phase 1 files and outputs. Work under `phase2/`.

**Dependencies** · 01–06

## Implementation

- Implement a simulator that starts with temperature, humidity and rainfall, reveals a measurement only after purchase, and never passes labels or hidden values to policies. Add equal costs, relative costs (pH 1, N 4, P 3, K 3), and a bundled NPK schedule with explicit overlap handling.
- Implement conditional Gaussian mixture sampling with posterior class weights, stable covariance solves and distinct observation and future measurement noise. Start at 100 samples per candidate. Rank affordable actions by expected reduction in provisional conformal set size per cost, with an explicit empty-set penalty, deterministic ties and declared stopping rules.
- Implement A0–A9 (full, none, random, cheapest, fixed, static best subset, entropy per cost, set-size without cost, proposed, and isolated oracle). Develop provisional thresholds and tune on policy development only. Freeze each policy/budget/condition before calibrating its terminal outputs on the separate calibration split.

## Acceptance checks and handoff

Test conditional moments, budget bounds, bundle accounting, stopping, hidden-value isolation with spy tests and same-seed trace replay. Log actions, utility, costs and stop reason. Intermediate sets are provisional.

Run the relevant checks, record the verification commands and resulting paths, and report any blocked checks or deviations before handing off to the next prompt.


## Protocol and persistent handoff

Follow [the research protocol](../RESEARCH_PROTOCOL.md). Update [implementation status](../IMPLEMENTATION_STATUS.md) after this prompt with files, commands, test outcomes, measured results and their partition, unresolved issues and decisions for the next stage.

Enumerate all 16 soil subsets on development data and freeze the best feasible static subset per budget. Use identical classifier, sampler, sampling count, costs, budget and stopping rules for entropy and set-size policies. Document bundle reachability and the controlled objective comparison.
