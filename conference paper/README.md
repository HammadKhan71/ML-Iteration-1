Canonical editable sources are in **overleaf/**. The two final PDFs and the upload-ready ZIP are in this folder. Paths in the project guide below are relative to overleaf/.

# TERRA: verified IEEE conference manuscript

Updated 7 December 2026. The existing supplied LaTeX manuscript was regenerated and reviewed against the local research repository. Measured results, all 13 citations, authors, affiliation and limitations are preserved. No model was trained and no experiment was rerun.

## Compile on Overleaf

Upload the ZIP as a project, select pdfLaTeX and choose:

| Main document | Output | Purpose |
| --- | --- | --- |
| ieee_submission.tex | ieee_submission.pdf | Standard IEEEtran conference layout |
| main.tex | main.pdf | Centered Abstract heading; presentation variant |

Both PDFs have 15 US Letter pages. IEEEtran.cls, IEEEtran.bst, references.bib, figures and the four frozen CSVs are included. Overleaf needs no external paths, Python, PlantUML, shell escape or experiment execution. Both versions use the same main.tex body.

Locally run pdfLaTeX, BibTeX, then pdfLaTeX twice per entry point. Alternatively run `python compile_and_verify.py` with PyMuPDF, Pillow and pandas installed. The script also checks the original repository when present; from a standalone extracted ZIP it checks the sources, tables and compiled PDFs without that optional repository audit.

**Edit main.tex directly.** build_paper.py is the supplied archival authoring generator and can overwrite later manual improvements. It is not the compile command. make_figures.py and render_diagrams.py are optional regeneration tools; all graphics are already compiled.

## Improvements in this revision

- PDF 1.7 output matches the included PlantUML PDFs and removes inclusion-version warnings.
- Probabilities and observed-feature subscripts in the problem formulation use mathematical typesetting.
- Reference columns are better balanced for the local pdfLaTeX build.
- The two raster result figures used in the manuscript are replaced with vector renderings of the local final originals. Their Type 3 glyphs are converted to vector outlines without rasterization; byte-identical original PDFs and PNGs are also retained. No plotted values change.
- IEEEtran.bst and compile_and_verify.py are included for a self-contained, auditable build.

## Fresh verification

verification_current.json records checks on 7 December 2026. All four CSVs match local final results exactly; every numeric cell in Tables V–VIII matches its CSV at the printed precision. All 67 frozen inputs pass SHA-256 verification. Supplied original result images and the two added vector originals match local final artifacts.

Both PDFs have embedded fonts, no Type 3 fonts, no unresolved citations or cross-references, no overfull boxes and no extracted text outside page bounds. Every page was rendered and visually reviewed. The ten figures, eight tables, 16 numbered equations, 193-word abstract and six index terms are retained. Source_manifest.json is the unchanged supplied asset manifest; release_manifest.json identifies current release files. verification.json is historical; verification_current.json is current.

The fresh audit is an integrity/presentation check, not an independent experimental reproduction. The paper's historical 131 passing tests remain attributed to the original research verification; they were not rerun here.

Dataset SHA-256: `54a5a6e5408668e668667efc50de2fc867c1b875e0431b4f54dd331b0a109a4e`.

Final freeze SHA-256: `d079b6db88d8a835a477a399928cff0f8342c3d1114e5d034a46ecf78b75045c`.

## Diagrams and supporting material

The manuscript uses the supplied PlantUML diagrams and compiled vector PDFs. supplementary/ contains two additional explanatory PlantUML diagrams per contribution (six total), their vector/PNG renderings and the complete repository graph collection. These supporting files do not alter the manuscript's scientific content or page count. They are not experimental outcomes.

## Submission scope

Read SUBMISSION_CHECKS.md. No venue has been specified. Confirm its page limit (current length: 15 pages), paper size, anonymous-review rules, author contact/ORCID requirements, student-ID policy and any copyright/PDF eXpress requirements. The centered Abstract variant is customized; ieee_submission.tex is the standard-layout candidate. No venue certification, acceptance or completed external submission is claimed.

Historical Phase 1 test exposure, development reuse, fixed stratification, synthetic errors/costs, calibration mismatch and conditional uncertainty intervals remain explicit. A8 loses accuracy to entropy acquisition; full covariance alone is not consistently better. No field, yield, revenue, geographical-transfer or individual-farm reliability claim was added.
