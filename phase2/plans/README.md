# Phase 2 implementation prompts

Use these prompts in order from the repository root. This checkout keeps Phase 1 at the root, so all Phase 2 implementation belongs under `phase2/`. Each subplan is a standalone coding prompt. Run its checks before advancing and record blockers, commands, and paths for the next prompt.

The [source implementation plan](https://chatgpt.com/library?file_id=libfile_67a339704e7c8191b228571ae9f01d63&account_id=personal) defines three contributions. Prompts 3–4 cover correlation-aware classification, 5–6 cover conformal prediction, and 7–8 cover cost-aware acquisition and integrated validation.

| Prompt | Scope | Depends on |
| --- | --- | --- |
| [01](./01-foundation.md) | Audit the dataset and reproduce Phase 1 | None |
| [02](./02-corruption.md) | Build the corruption engine | 01 |
| [03](./03-gaussian.md) | Implement robust Gaussian classifiers | 01–02 |
| [04](./04-robustness.md) | Test Contribution 1 independently | 01–03 |
| [05](./05-conformal.md) | Implement split and Mondrian conformal prediction | 01–04 |
| [06](./06-reliability.md) | Evaluate conformal reliability | 01–05 |
| [07](./07-acquisition.md) | Implement cost-aware adaptive acquisition | 01–06 |
| [08](./08-integrated-evaluation.md) | Run integrated experiments and ablations | 01–07 |
| [09](./09-dashboard-report.md) | Build the research dashboard and report | 01–08 |


## Protocol and persistent handoff

Follow [the research protocol](../RESEARCH_PROTOCOL.md). Update [implementation status](../IMPLEMENTATION_STATUS.md) after this prompt with files, commands, test outcomes, measured results and their partition, unresolved issues and decisions for the next stage.
