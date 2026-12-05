# Prompt 02 — Build the corruption engine

Implement this subplan in the existing ML-Iteration-1 checkout. Read [the prompt index](./README.md) first. Preserve the Phase 1 files and outputs. Work under `phase2/`.

**Dependencies** · 01

## Implementation

- Create `phase2/src/corruption.py` and scenario configs. Implement seeded MCAR, MAR dependent on observed covariates, MNAR dependent on the value hidden, and structured masks S1–S8 from the source plan. Represent missing values as NaN plus an observation mask. Cover missing rates 0–70% in 10-point increments.
- Add Gaussian noise at fit-standard-deviation multipliers 0, .05, .10, .20, .30 and .50. Add temperature +2/+4°C, rainfall −10/−20%, humidity −5/−10 percentage points and combined perturbations. Declare the order of combined transforms. Generate each scenario once per seed and share outputs across methods. Track assumed versus injected noise separately. Treat held-out feature-range evaluation as a distinct protocol with its own splits.

## Acceptance checks and handoff

Test same-seed reproducibility, no mutation, clean identity, mask semantics, rates, noise variance, and shift units. Label scenarios as simulated and preserve labels for sensitivity analysis.

Run the relevant checks, record the verification commands and resulting paths, and report any blocked checks or deviations before handing off to the next prompt.


## Protocol and persistent handoff

Follow [the research protocol](../RESEARCH_PROTOCOL.md). Update [implementation status](../IMPLEMENTATION_STATUS.md) after this prompt with files, commands, test outcomes, measured results and their partition, unresolved issues and decisions for the next stage.
