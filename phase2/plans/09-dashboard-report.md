# Prompt 09 — Build the research dashboard and report

Implement this subplan in the existing ML-Iteration-1 checkout. Read [the prompt index](./README.md) first. Preserve the Phase 1 files and outputs. Work under `phase2/`.

**Dependencies** · 01–08

## Implementation

- Build the Streamlit dashboard after results exist. Add Overview, Robustness Lab, Conformal Center, Acquisition Simulator, Experiments and Model Audit. Use saved measured results and shared inference functions. Provide controls for masks, perturbations, coverage and budget; distinguish provisional live sets from final calibrated outputs. Handle missing artifacts with actionable messages.
- Prepare the six-page-minimum conference-style manuscript covering the base paper, related work, three contributions, experimental protocol, results, ablations and threats to validity. Keep simulated perturbations and costs labeled. Leave satellite integration as future work. Document dataset setup, exact reproducibility commands and demo flow.

## Acceptance checks and handoff

Verify all six tabs, replay a seeded trace, match report values to generated tables, and check that commands run from a fresh checkout with the documented dataset.

Run the relevant checks, record the verification commands and resulting paths, and report any blocked checks or deviations before handing off to the next prompt.


## Protocol and persistent handoff

Follow [the research protocol](../RESEARCH_PROTOCOL.md). Update [implementation status](../IMPLEMENTATION_STATUS.md) after this prompt with files, commands, test outcomes, measured results and their partition, unresolved issues and decisions for the next stage.
