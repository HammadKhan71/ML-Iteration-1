# Prompt 05 — Implement split and Mondrian conformal prediction

Implement this subplan in the existing ML-Iteration-1 checkout. Read [the prompt index](./README.md) first. Preserve the Phase 1 files and outputs. Work under `phase2/`.

**Dependencies** · 01–04

## Implementation

- Implement score 1 − p(true class), corrected rank ceil((n+1)(1−alpha)), inclusive threshold ties and full sets when rank exceeds n. Implement Mondrian groups for 0–2, 3–4 and 5–7 observed features, with full-label fallback under a predeclared low-support rule. Store support counts and class ordering.
- Support 80/90/95/99% nominal coverage. Make optional temperature scaling a development-only operation. Separate provisional thresholds for policy development from final thresholds fitted on calibration records.

## Acceptance checks and handoff

Test quantile rank (503 of 528 at 95%), ties, unseen groups, sparse groups, class mapping and empty/singleton/full sets.

Run the relevant checks, record the verification commands and resulting paths, and report any blocked checks or deviations before handing off to the next prompt.


## Protocol and persistent handoff

Follow [the research protocol](../RESEARCH_PROTOCOL.md). Update [implementation status](../IMPLEMENTATION_STATUS.md) after this prompt with files, commands, test outcomes, measured results and their partition, unresolved issues and decisions for the next stage.
