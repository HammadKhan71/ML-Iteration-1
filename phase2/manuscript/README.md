# Conference-style manuscript

`Crop_Research_Manuscript.pdf` is an eight-page, two-column manuscript with an editable Markdown companion. `build.py` generates Tables A-D directly from frozen CSV artifacts and embeds measured final figures. It covers the base paper, related work, all three components, protocol, paired analysis, ablations, negative findings, validity limits, reproduction and references.

Rebuild from the repository root:

```powershell
python -m phase2.manuscript.build
```

Every page is rendered under `previews/` for visual inspection. `verification.json` records page counts and text checks. The numeric claim ledger is `../dashboard/artifacts/claim_verification.json`; statistical endpoint interpretation is in `../results/final/STATISTICAL_ENDPOINT_NOTES.md`.

The manuscript is a research project document, not a claim of peer-reviewed acceptance. Before external submission, confirm the author list, affiliation, venue-specific template and dataset provenance/license requirements. Do not change frozen final policies in response to these results without a new, disclosed exploratory study and independent validation data.
