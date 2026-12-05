# Prompt 08 — Run integrated experiments and ablations

Implement this subplan in the existing ML-Iteration-1 checkout. Read [the prompt index](./README.md) first. Preserve the Phase 1 files and outputs. Work under `phase2/`.

**Dependencies** · 01–07

## Implementation

- Add a reproducible run entry point and execute E1–E7 after development smoke runs pass. Save resolved configs, source and split hashes, seeds and package versions. Run E6 at matched budgets and E7 with diagonal covariance, noise modeling removed, global/Mondrian calibration and entropy or unweighted acquisition substitutions.
- Document final calibration conditions for every policy and budget where coverage validity is claimed. Bootstrap record IDs in pairs across methods with repeated corruptions kept together by record. Report macro F1, coverage and set size alongside cost, runtime and the cost frontier. Compare set sizes at comparable coverage and report negative findings.

## Acceptance checks and handoff

Generated tables and figures for H1–H3, row-level results, seed sensitivity, ablation results, and an end-to-end test. Demo targets and synthetic costs are assumptions, not measured gains.

Run the relevant checks, record the verification commands and resulting paths, and report any blocked checks or deviations before handing off to the next prompt.


## Protocol and persistent handoff

Follow [the research protocol](../RESEARCH_PROTOCOL.md). Update [implementation status](../IMPLEMENTATION_STATUS.md) after this prompt with files, commands, test outcomes, measured results and their partition, unresolved issues and decisions for the next stage.

Before final calibration or test predictions, save and verify the freeze manifest defined in the research protocol. Calibrate each frozen terminal procedure on the 528 independent records and evaluate on the 440 locked records. Log final-test executions and disclose revisions prompted by them.
