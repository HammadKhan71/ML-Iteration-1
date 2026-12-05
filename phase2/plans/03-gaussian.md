# Prompt 03 — Implement robust Gaussian classifiers

Implement this subplan in the existing ML-Iteration-1 checkout. Read [the prompt index](./README.md) first. Preserve the Phase 1 files and outputs. Work under `phase2/`.

**Dependencies** · 01–02

## Implementation

- Implement M1–M8 and a Phase 2 EGNB baseline using the same fitting records. Keep original M0 as a historical reference. Put all scaler/imputer fitting inside fitting folds. Implement class priors, means, diagonal and full covariance, shrinkage toward the diagonal plus jitter, observed-submatrix marginalization, and Gaussian noise variance addition in standardized units.
- Tune shrinkage {0,.05,.10,.25,.50,.75,1} using fit-only CV. Use stable Cholesky solves and logsumexp, return priors for empty masks, and validate observation and variance inputs. Use the same variance convention for the controlled diagonal/full comparison.

## Acceptance checks and handoff

Verify against SciPy likelihoods, equivalent diagonal NB, zero-noise parity, singular covariance, all-missing priors and normalized posteriors.

Run the relevant checks, record the verification commands and resulting paths, and report any blocked checks or deviations before handing off to the next prompt.


## Protocol and persistent handoff

Follow [the research protocol](../RESEARCH_PROTOCOL.md). Update [implementation status](../IMPLEMENTATION_STATUS.md) after this prompt with files, commands, test outcomes, measured results and their partition, unresolved issues and decisions for the next stage.
