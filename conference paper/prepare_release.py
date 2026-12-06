"""Package the reviewed supplied LaTeX project; never execute experiments."""
from pathlib import Path
import hashlib,json,shutil,zipfile
ROOT=Path(__file__).resolve().parent
P=ROOT/'overleaf'
README='''# TERRA: verified IEEE conference manuscript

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
'''
CHECKS='''# Submission checks — 7 December 2026

| Check | Verified finding |
| --- | --- |
| Standard layout | ieee_submission.tex; default IEEEtran conference abstract |
| Reading variant | main.tex; centered Abstract heading |
| Compiler | pdfLaTeX + BibTeX + two further pdfLaTeX passes |
| Length and paper | Both: 15 pages; US Letter; standard IEEEtran 10-point body and margins |
| Scientific preservation | Results, citations, authors, affiliation and limitations retained |
| Research integrity | All 67 frozen inputs freshly verified; no numerical source edits |
| Result tables | Every printed numeric cell in Tables V–VIII checked against four matching local CSVs |
| Figures | Ten figures, all included as vector PDFs; original supplied assets retained |
| Diagrams | Three supplied diagrams retained; six extra contribution diagrams in supporting material |
| Citations | All 13 keys cited and resolved; no undefined cross-references |
| Fonts | All fonts embedded; no Type 3 fonts |
| Overflow | No overfull boxes, inclusion-version warnings or extracted text beyond the page |
| Visual review | Every page rendered/reviewed; diagrams, tables, bibliography and abstract variants inspected |
| Abstract and keywords | One 193-word paragraph; six index terms |
| Research components | All requested title/author, abstract, keyword and substantive sections present |
| Packaging | Class/style, bibliography, figures and data are local to the Overleaf ZIP |
| Numerical work | No model training, experiment reruns or new outcomes |

Machine-readable findings: verification_current.json. Historical verification.json and the historical 131-test count are clearly distinguished from this fresh presentation audit. Some underfull-box diagnostics remain in justified prose; they are spacing messages, not overflow.

## Venue-specific checks still required

No conference has been named. Confirm the page cap (15 pages), paper size, anonymization, contact/ORCID details, student IDs, copyright notice and submission-system/PDF eXpress requirements. Do not describe the centered Abstract variant as the default IEEE template. No email, funding, corresponding author or conference was invented. No external submission was performed.

## Scientific qualifications retained

Historical test exposure; development reuse; fixed quotas; one balanced tabular dataset; simulated errors, missingness and costs; qualified exchangeability; calibration mismatch; record-cluster intervals conditional on fitted thresholds; negative covariance/acquisition findings; no agronomic, field-deployment or individual-farm guarantee.
'''

def main():
    v=json.loads((P/'verification_current.json').read_text())
    assert v['passed']
    (P/'README.md').write_text(README,encoding='utf-8')
    (P/'SUBMISSION_CHECKS.md').write_text(CHECKS,encoding='utf-8')
    sup=P/'supplementary';sup.mkdir(exist_ok=True)
    shutil.copytree(ROOT/'diagrams',sup/'contribution_diagrams',dirs_exist_ok=True)
    shutil.copytree(ROOT/'figures/all_repository_graphs',sup/'all_repository_graphs',dirs_exist_ok=True)
    # Record graph provenance without interpreting any new experimental result.
    graphmap={str(p.relative_to(sup)).replace('\\','/'):str(p.relative_to(sup/'all_repository_graphs')).replace('\\','/') for p in (sup/'all_repository_graphs').rglob('*') if p.is_file()}
    (sup/'README.md').write_text('''# Supporting visuals

contribution_diagrams/: two conceptual PlantUML diagrams for each contribution (c1 robust inference, c2 conformal reliability, c3 measurement acquisition); editable .puml, SVG, vector PDF and PNG.

all_repository_graphs/: existing Phase 1 and Phase 2 plots copied without changing their contents, with their original relative repository paths. Development plots remain development evidence, not final-test results. Use the phase2/results/final/figures subset for the final study. The main paper uses the exact figures declared in its LaTeX source.

These are separate supporting files and are not inserted into either 15-page manuscript. No new training or experimental observations were created.
''',encoding='utf-8')
    (sup/'graph_provenance.json').write_text(json.dumps(graphmap,indent=2))
    # Include compact original audit records to accompany the exact result tables.
    evidence=P/'evidence';evidence.mkdir(exist_ok=True)
    for n in ['freeze_manifest.json','freeze_manifest.sha256','verification.json','completion.json','hypothesis_assessment.json','H1_paired_classification.csv','H2_paired_reliability.csv','H3_paired_acquisition.csv','STATISTICAL_ENDPOINT_NOTES.md']:
        src=ROOT.parent/'phase2/results/final'/n
        if src.exists():shutil.copy2(src,evidence/n)
    names=['ieee_submission.pdf','main.pdf','README.md','SUBMISSION_CHECKS.md','verification_current.json']
    for n in names:shutil.copy2(P/n,ROOT/n)
    skip={'.aux','.log','.out','.blg','.synctex.gz','.fdb_latexmk','.fls','.pyc'}
    files=[p for p in P.rglob('*') if p.is_file() and 'review' not in p.relative_to(P).parts and '__pycache__' not in p.parts and p.suffix not in skip and p.name!='release_manifest.json']
    manifest={p.relative_to(P).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (P/'release_manifest.json').write_text(json.dumps(manifest,indent=2))
    with zipfile.ZipFile(ROOT/'TERRA_IEEE_Overleaf_Submission_Ready.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in files+[P/'release_manifest.json']:z.write(p,p.relative_to(P).as_posix())
    print('Release:',ROOT/'TERRA_IEEE_Overleaf_Submission_Ready.zip')
    print('Files:',len(files)+1)

if __name__=='__main__':main()
