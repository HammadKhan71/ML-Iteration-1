# Scientific and formatting verification

## Authority and scope

The original Conference_Paper.pdf controls scope and numbering. The Git-tracked LaTeX precursor supplies the editable equations, tables and bibliography. The frozen Phase 2 evidence under phase2/results/final controls final experimental values. The freeze manifest digest agrees with its sidecar, and all 67 input and code files named by it pass SHA-256 verification. The four conference summary CSVs and three paired-comparison CSVs agree byte-for-byte with the workspace frozen outputs. This editorial audit used saved artifacts and performed no fitting, retuning, or new model evaluation.

## Numerical verification

| Checkpoint | Verified value | Source or check |
| --- | --- | --- |
| Dataset and classes | 2,200 records, 22 crops, 100 records per crop, seven features | Raw CSV, dataset audit and frozen split |
| Fit / development / final calibration / test | 990 / 242 / 528 / 440 | Exact original row IDs are disjoint, cover all rows and preserve class quotas of 45 / 11 / 24 / 20 |
| Gaussian shrinkage | 0.50 | Gaussian model configuration and fitting diagnostics |
| Mean absolute off-diagonal correlation | 0.0576 | Fitting verification records 0.05764855975476975 |
| Tests | 131 passed | Frozen preflight XML lists 131 test cases and zero failures, errors or skips |
| Acquisition simulation | 100 prospective samples per action | Frozen configuration and candidate scorer |
| Missing-input macro F1 | 0.5682 median, 0.8386 M4 | Table A, equal-weight summary of the declared 28 missing-input conditions across ten seeds |
| Positive matched-noise macro F1 | 0.8119 M7, 0.9213 M8 | Table A, five positive matched Gaussian-noise conditions across ten seeds |
| Matched M8 global conformal | 95.73% coverage, 2.477 labels | Table B, 95% target, 24 matched conditions × ten seeds × 440 records |
| A8 primary noisy acquisition | 90.00% accuracy, 0.354 mean relative cost | Table C, schedule B, budget 11, three seeds |
| A6 entropy acquisition | 96.14% accuracy, 1.086 mean relative cost | Same Table C condition and budget |

- Recomputed all Table A summary cells from the 5,940 saved classification metric rows. The unperturbed value is 0.9909 for each displayed procedure. The M7-versus-M4 direction counts are 14 improvements, 45 declines and seven ties over 66 conditions. The added E4 illustration, M8 with rainfall reduced by 20%, has mean macro F1 0.8919743586 over ten saved seed rows, reported as 0.8920. The illustration summarizes an existing frozen experiment.
- Recomputed all Table B summary cells from the 7,920 saved reliability rows. For M8/global, 101,087 of 105,600 matched outcomes cover, and mean cardinality equals 2.4766098485. M8 global's relative mean-size reduction versus M4 global is 28.03%. The frozen H2 summary gives matched coverage means from 93.86% to 100% and zero reported conditional intervals wholly below target. The declared 95% mismatch contrasts average a 22.41-percentage-point loss.
- Reconstructed final global thresholds and Table C point endpoints for A0–A8 from 14,256 saved calibration terminals and 11,880 saved test terminals. Each policy–seed case uses one score per original calibration record, rank 503 of 528, and the same frozen policy for 440 original test records. Accuracy, coverage, mean size, empty-set rate, mean cost, zero-cost rate, final singleton rate and initial singleton rate agree with the saved summaries. The access log places acquisition calibration-terminal runs ahead of the corresponding test-terminal runs. The recorded full experiment totals are 180,576 calibration and 150,480 test episodes.
- Checked the displayed Table VIII cells and the reported clean operating points against final_ablation_table.csv. Checked the acquisition contrasts and bounds against H3 and Table C. A8 versus A1 gains 4.92 percentage points of accuracy (paired interval 3.48–6.52) and reduces mean set size by 0.183 (reduction interval 0.154–0.214). A8 versus A6 saves 0.732 cost units (0.639–0.849) and loses 6.14 accuracy points (4.62–7.80). Its mean set size rises by 0.189 and its coverage drops by 0.91 percentage points. The individual and paired intervals condition on the fitted thresholds and original split.
- Verified the broader setup counts and historical EGNB reference against the completion and Phase 1 records. The historical test accuracy is 99.5455% before rounding and carries prior test exposure. The Phase 2 clean macro F1 is a separate endpoint with a different fit size. The freeze records the software environment, and completion.json supplies the three runtime values.

## Source differences and interpretation

| Source difference or ambiguity | Resolution |
| --- | --- |
| The PDF is newer than the tracked editable manuscript. | The PDF controlled substantive comparison and numbering. The earlier Git source supplied native math, tables, diagrams, references and the base template. |
| Conference rounded headline values versus full-precision CSVs. | The displayed precision agrees with the frozen run. This includes 95.7263% → 95.73%, 2.4766 → 2.477, 0.353788 → 0.354 and 1.085606 → 1.086. |
| The 22-record development pilot gives equal point accuracy for A6 and A8, while the frozen final comparison differs. | The pilot is identified as development evidence. The principal conclusion uses the noisy final-test schedule B budget-11 cell. |
| The earlier reliability handoff reports about 27.09 percentage points of mismatch degradation. | That number comes from a development analysis. The final manuscript uses 22.41 percentage points from the frozen declared 95% mismatch contrasts. |
| The legacy macro_f1_cluster_p field is named as if it tested F1. | The actual test uses paired per-record mean correctness with zsplit zero handling. F1 uncertainty uses the confusion-count bootstrap. H3 accuracy_p uses the default Wilcoxon zero handling for the same correctness endpoint. |
| Earlier prose compresses the public purchase history, entropy comparator and candidate caching. | The revised explanations follow the frozen implementation. The ordinary state exposes purchased-feature history. A6 guards empty sets with log(22)+1. The final cache can evaluate unaffordable candidates and filters them before selecting an action. |
| The supplied plots include publication variants of two saved research plots. | The included outlined mismatch and accuracy–cost graphics are the exact supplied PDF assets. The original figure data and all five derived result plots are preserved. No experimental result was changed for presentation. |

Source inspection covered phase2/src/gaussian.py, corruption.py, conformal.py, acquisition.py, final_evaluation.py, and the frozen e08_final.py and e08_report.py workflow. It supports the revised explanations of observed-submatrix inference, noise-variance scaling, rank and support fallback, conditional-mixture sampling, guarding, stopping and terminal calibration. Finite-sample coverage remains conditional on the required exchangeability assumptions. The fixed quotas, repeated development use, historical exposure, synthetic shifts and costs, potential incorrect singleton stops, weak correlations and absence of independently validated field outcomes remain explicit.

## Preservation and IEEE rendering

- All 16 numbered displays are identical to the tracked LaTeX mathematics and preserve the numbering in the supplied PDF. All eight table bodies and their values are preserved. All ten figure files, underlying supplied diagram sources and summary CSVs match byte-for-byte. Figure order remains 1–10 and table order I–VIII.
- The unchanged bibliography contains 13 entries and the compiled citation order matches the supplied PDF. The title, author order, student IDs and affiliation match the source. The regenerated manuscript omits the Acknowledgment section. The author review records the scope of the prose assistance.
- The pdfLaTeX/BibTeX build uses IEEEtran in conference mode on US Letter with two text columns, the native abstract and index terms, and no page-margin or base-font size override. Figure captions are below their graphics and table captions above their bodies. All fonts are embedded and no Type 3 fonts are present.
- All 13 rendered pages were visually inspected. Figure and table labels, math, figure/caption placement, the two-column page flow and the last reference page were checked. No overlaps, clipping, or unresolved references were seen. The final log reports no overfull boxes, missing files, undefined references or duplicate labels. Three underfull vertical-box diagnostics remain where floating figures lead to stretch between text blocks. Those pages are legible and their gaps were reviewed.
- The target conference was unspecified. A venue's page cap, review anonymity, copyright block and submission/PDF validation requirements need venue-specific confirmation.

Template reference: [IEEE Author Center conference authoring tools and templates](https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/authoring-tools-and-templates/).

The follow-up prose pass preserves the scientific verification above. The revised source was checked against the preceding source for identical equations, table bodies, figure environments, citation and reference commands, and numerical tokens in the changed scientific passages. The 13-page rebuild changed the renders of pages 1–4, 9, 12 and 13, which were checked visually. The other six pages were pixel-identical to the earlier inspected renders.

## Full manuscript rewrite verification

Compared the complete rewritten source with the preceding version. All quantitative values, author details, section headings, figure inclusions, numbered displays, table bodies, and citation order were retained. Figures, diagram sources, evidence and tabular data match the previous archive byte for byte. The regenerated bibliography is identical. The paper still has 13 US Letter pages. Every page was rendered and inspected, including the adjusted last-page bibliography split. All fonts are embedded and the final build has no unresolved cross-references or overfull boxes. It reports five vertical spacing diagnostics in the float-heavy layout. The earlier comparison and experimental audit above still apply.
