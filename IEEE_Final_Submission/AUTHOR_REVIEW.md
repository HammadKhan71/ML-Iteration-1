# Author review before submission

1. **Confirm the applicable AI-use permissions.** OpenAI Codex assisted with revising the prose in the Abstract, Sections I–IX and captions. The Acknowledgment section was removed from the manuscript at the author’s request. Sections 6.3 and 8 of the FAST-NUCES undergraduate handbook address research use, supervisor or faculty approval, and circumstances requiring attribution. The authors should obtain the applicable approval, check their project or course instructions, and independently review or replace generated prose as required before submitting. IEEE conference policy asks authors to identify the tool, affected sections and level of use. [FAST-NUCES handbook, pp. 45–47](https://nu.edu.pk/public/downloads/Academic_Rules_Handbook_2025.pdf#page=49) · [IEEE conference submission policies](https://conferences.ieeeauthorcenter.ieee.org/author-ethics/guidelines-and-policies/submission-policies/#guidelines-for-artificial-intelligence-ai-generated-text)
2. **Confirm venue-specific requirements.** The 13-page PDF uses IEEEtran conference mode. The intended venue determines page limits, any anonymized review version, and any camera-ready or IEEE PDF validation steps. Check any venue-approved author IDs and affiliation conventions against the displayed original metadata. [IEEE conference publishing information](https://events.ieee.org/planning-basics/ieee-conference-publications/publishing-information-for-ieee-conference-authors/)
3. **Review the protocol wording and design rationale.** The manuscript states the recorded selection grids, guard penalty, stopping semantics, grouping and cost schedules. Confirm whether there is additional author-documented rationale for the observation-count boundaries, confidence screen or cost values. The prose gives their mathematical and implementation consequences from the evidence. The costs are synthetic and any claims about agronomic relevance require field evidence.
4. **Verify what can be shared for reproduction.** The ZIP includes LaTeX dependencies, graphics, diagram sources and selected evidence. The workspace remains the source for the exact raw benchmark, fitted models, row-level traces and full research implementation. Confirm provenance and redistribution terms before making a public research archive. The paper keeps prior Phase 1 test exposure, repeated development reuse and the lack of independent field validation visible.
5. **Confirm the underlying references during author sign-off.** The existing 13 BibTeX entries and numbering are preserved. If the conference requires metadata fixes or DOI display, verify changes against the cited publications and dataset distribution. The bibliography's existing dataset access date is preserved.

## Building the submission

Extract the ZIP and run these commands from its root with a standard MiKTeX or TeX Live installation. On Overleaf, select Conference_Paper_Final.tex as the main document and pdfLaTeX as the compiler.

    pdflatex -interaction=nonstopmode -halt-on-error Conference_Paper_Final.tex
    bibtex Conference_Paper_Final
    pdflatex -interaction=nonstopmode -halt-on-error Conference_Paper_Final.tex
    pdflatex -interaction=nonstopmode -halt-on-error Conference_Paper_Final.tex

IEEEtran.cls and IEEEtran.bst are included. Standard LaTeX packages and fonts come from the TeX distribution. The PlantUML source is included for maintenance. The build uses its existing PDF graphics.
