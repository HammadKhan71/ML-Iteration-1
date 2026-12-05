# Prompt 04 — Test Contribution 1 independently

Implement this subplan in the existing ML-Iteration-1 checkout. Read [the prompt index](./README.md) first. Preserve the Phase 1 files and outputs. Work under `phase2/`.

**Dependencies** · 01–03

## Implementation

- Build E2 missingness, E3 noise, and E4 synthetic shift runners. Compare imputation, diagonal marginalization and full covariance for E2; compare M4/M7/M8 for E3, with matched and misspecified noise assumptions; compare clean-capable baselines for E4 and specify any missing-input adapters. Run all comparisons and predictive plots on development data. Reserve the locked test for Prompt 08. Freeze scenario grids using development evidence.
- Record row-level outcomes keyed by model, scenario, seed and row ID. Summarize macro F1, accuracy, log loss, Brier score and per-crop recall. Report M4 vs M7 and M7 vs M8 separately.

## Acceptance checks and handoff

Missingness/noise curves, shift table, paired comparisons, failure cases and H1 assessment. Verify identical transformed inputs across methods and no fit on test.

Run the relevant checks, record the verification commands and resulting paths, and report any blocked checks or deviations before handing off to the next prompt.


## Protocol and persistent handoff

Follow [the research protocol](../RESEARCH_PROTOCOL.md). Update [implementation status](../IMPLEMENTATION_STATUS.md) after this prompt with files, commands, test outcomes, measured results and their partition, unresolved issues and decisions for the next stage.
