# Prompt 01 — Audit the dataset and reproduce Phase 1

Implement this subplan in the existing ML-Iteration-1 checkout. Read [the prompt index](./README.md) first. Preserve the Phase 1 files and outputs. Work under `phase2/`.

**Dependencies** · None

## Implementation

- Inspect the root runner, Phase 1 config, loader, saved audit, split indices, and metrics. Create an additive `phase2/` package and test/config folders. Restore the documented CSV if available and verify its hash, row order, schema, labels, class balance, duplicates and near duplicates. If the source cannot be verified, flag the blocker and do not silently reuse positional indices.
- Validate the original 440 test rows and stratify the remaining 1,760 into 990 fit, 242 policy development and 528 final calibration rows (seed 42). Check that all partitions are exhaustive and disjoint. Save indices, source hash and seed. Read saved EGNB/GNB results as historical references. Train Phase 2 baselines on fitting rows and evaluate on development rows. Defer fresh historical test reproduction to Prompt 08. Use fit-only CV for feature-subset comparisons, class-wise correlations and exploratory plots; keep the test set out of model and policy decisions.

## Acceptance checks and handoff

Verified split manifest, audit results under `phase2/results/audit/`, baseline reproduction notes, and tests for split integrity and provenance.

Run the relevant checks, record the verification commands and resulting paths, and report any blocked checks or deviations before handing off to the next prompt.


## Protocol and persistent handoff

Follow [the research protocol](../RESEARCH_PROTOCOL.md). Update [implementation status](../IMPLEMENTATION_STATUS.md) after this prompt with files, commands, test outcomes, measured results and their partition, unresolved issues and decisions for the next stage.
