# Prompt 06 — Evaluate conformal reliability

Implement this subplan in the existing ML-Iteration-1 checkout. Read [the prompt index](./README.md) first. Preserve the Phase 1 files and outputs. Work under `phase2/`.

**Dependencies** · 01–05

## Implementation

- Build E5 with global versus Mondrian thresholds and diagonal versus full Gaussian probabilities. Within development data, use disjoint provisional calibration and evaluation portions with matching corruption mechanisms in matched runs. Reserve final calibration and locked test records for Prompt 08 after freezing. Explicitly evaluate clean-calibrated thresholds on corrupted or shifted development evaluation inputs as mismatched stress tests. Use 90% as primary and 95% as sensitivity.
- Report empirical coverage, coverage gap, mean set size, group support, singleton accuracy and empty-set rate. Use actual counts and paired row-level intervals; label marginal and group results separately.

## Acceptance checks and handoff

Coverage versus target plots, set-size tables and H2 assessment. State exchangeability assumptions and record mismatched results as empirical coverage.

Run the relevant checks, record the verification commands and resulting paths, and report any blocked checks or deviations before handing off to the next prompt.


## Protocol and persistent handoff

Follow [the research protocol](../RESEARCH_PROTOCOL.md). Update [implementation status](../IMPLEMENTATION_STATUS.md) after this prompt with files, commands, test outcomes, measured results and their partition, unresolved issues and decisions for the next stage.
