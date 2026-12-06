"""Compile supplied manuscript variants and audit presentation without experiments.

Requires pdfLaTeX/BibTeX, PyMuPDF, Pillow and (for local data audit) pandas.
Overleaf needs only the .tex/.bib/.cls/.bst files and included figure PDFs.
"""
from pathlib import Path
import hashlib,json,re,shutil,subprocess,sys
import pymupdf
from PIL import Image,ImageDraw

P=Path(__file__).resolve().parent
R=P/'review';R.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(args):
    c=subprocess.run(args,cwd=P,capture_output=True,text=True,encoding='utf-8',errors='replace')
    (R/(args[0]+'_'+args[-1].replace('.tex','')+'.txt')).write_text(c.stdout+c.stderr,encoding='utf-8')
    if c.returncode:raise RuntimeError(c.stdout[-4000:]+c.stderr[-1000:])
    return c.stdout

def main():
    source=(P/'main.tex').read_text(encoding='utf-8')
    cited=set(k.strip() for group in re.findall(r'\\cite(?:\[[^]]*\])?\{([^}]+)\}',source) for k in group.split(','))
    entries=set(re.findall(r'@\w+\s*\{\s*([^,]+),',(P/'references.bib').read_text()))
    report={'date':'2026-12-07','scope':'Compilation, repository/artifact comparison and presentation review only; no training or experiment execution.','citation_keys':sorted(cited),'bibliography_keys':sorted(entries),'missing_bibliography_keys':sorted(cited-entries),'uncited_bibliography_keys':sorted(entries-cited),'variants':{},'local_repository_audit':{}}
    original=json.loads((P/'source_manifest.json').read_text())
    report['original_supplied_asset_hashes_match']={n:sha(P/n)==h for n,h in original.items()}
    repo=P.parents[1]
    if (repo/'phase2/results/final').exists():
        import pandas as pd
        sys.path.insert(0,str(repo))
        from phase2.src.final_evaluation import verify_freeze
        final=repo/'phase2/results/final'
        frozen=verify_freeze(final/'freeze_manifest.json',repo)
        matches={}
        for p in (P/'data').glob('*.csv'):
            pd.testing.assert_frame_equal(pd.read_csv(p),pd.read_csv(final/p.name),check_exact=True)
            matches[p.name]=True
        figmatches={p.name:sha(p)==sha(final/'figures'/p.name) for p in (P/'figures').iterdir() if (final/'figures'/p.name).exists()}
        report['local_repository_audit']={'frozen_inputs_verified_now':len(frozen['hashes']),'freeze_sha256':sha(final/'freeze_manifest.json'),'all_four_csvs_exactly_match_local_results':matches,'original_figures_match_local_results':figmatches,'dataset_sha256':sha(repo/'phase2/data/Crop_recommendation.csv')}
    # Check every reported numeric table cell against its saved CSV source.
    import pandas as pd
    table_blocks={}
    for block in re.findall(r'\\begin\{table\*?\}.*?\\end\{table\*?\}',source,re.S):
        key=re.search(r'\\label\{([^}]+)\}',block)
        if key:table_blocks[key[1]]=block
    numeric_checks={}
    def check_rows(label,rows):
        block=table_blocks[label]
        for key,expected in rows:
            row=next(l for l in block.splitlines() if l.startswith(key+' &'))
            got=[v.replace('\\\\','').strip() for v in row.split('&')[1:]]
            assert got==expected,(label,key,got,expected)
        numeric_checks[label]=True
    a=pd.read_csv(P/'data/Table_A_robust_classification.csv')
    check_rows('tab:robust',[(key,[f'{r[c]:.4f}' for c in ['clean_f1','missing_input_f1','noisy_input_f1']]) for key,(_,r) in zip(['EGNB*','Median*','M4 diagonal','M7 full','M8 noise-aware'],a.iterrows())])
    b=pd.read_csv(P/'data/Table_B_conformal_reliability.csv')
    check_rows('tab:conformal',[(r.model[:2]+' / '+('G' if r.method=='global' else 'M'),[f'{100*r.final_coverage:.2f}',f'{r.mean_set_size:.3f}',f'{100*r.empty_rate:.2f}']) for _,r in b.iterrows()])
    c=pd.read_csv(P/'data/Table_C_adaptive_acquisition.csv')
    check_rows('tab:acquisition',[(key,[f'{100*r.accuracy:.2f}',f'{100*r.coverage:.2f}',f'{r.mean_set_size:.3f}',f'{100*r.empty_rate:.2f}',f'{r.mean_cost:.3f}']) for key,(_,r) in zip(['A0 Full','A1 None','A2 Random','A3 Cheapest','A4 Fixed order','A5 Static','A6 Entropy','A7 Unweighted','A8 Proposed'],c.iterrows())])
    ab=pd.read_csv(P/'data/final_ablation_table.csv');ab=ab[(ab.scenario=='noisy')&(ab.target==.95)&(ab.terminal_method=='global')]
    check_rows('tab:ablation',[(r.model[:2]+' / '+r.method,[f'{100*r.accuracy:.2f}',f'{100*r.coverage:.2f}',f'{r.mean_cost:.3f}']) for _,r in ab.iterrows()])
    report['all_numeric_result_table_cells_match_csv']=numeric_checks
    for name in ['ieee_submission','main']:
        run(['pdflatex','-interaction=nonstopmode','-halt-on-error',name+'.tex'])
        run(['bibtex',name])
        for _ in range(2):run(['pdflatex','-interaction=nonstopmode','-halt-on-error',name+'.tex'])
        log=(P/(name+'.log')).read_text(errors='replace')
        warnings=[s for s in log.splitlines() if any(x in s for x in ['Overfull','undefined','multiply defined','PDF inclusion','Rerun to get'])]
        doc=pymupdf.open(P/(name+'.pdf'));pages=[];fonts={};bounds=[]
        out=R/name;out.mkdir(exist_ok=True);thumbs=[]
        for i,page in enumerate(doc):
            page.get_pixmap(matrix=pymupdf.Matrix(1.5,1.5)).save(out/f'page_{i+1:02}.png')
            page.get_pixmap(matrix=pymupdf.Matrix(.65,.65)).save(out/f'thumb_{i+1:02}.png')
            thumb=Image.open(out/f'thumb_{i+1:02}.png').convert('RGB');thumbs.append(thumb)
            for font in page.get_fonts(full=True):
                xref=font[0]
                if xref:
                    extracted=doc.extract_font(xref)
                    fonts[str(xref)]={'name':font[3],'type':font[2],'embedded':bool(extracted[3])}
            spans=[s for b in page.get_text('dict')['blocks'] if 'lines' in b for l in b['lines'] for s in l['spans'] if s['text'].strip()]
            for s in spans:
                x0,y0,x1,y1=s['bbox']
                if x0<-.5 or y0<-.5 or x1>page.rect.width+.5 or y1>page.rect.height+.5:bounds.append({'page':i+1,'text':s['text'],'bbox':s['bbox']})
            pages.append({'page':i+1,'characters':len(page.get_text()),'text_bounds':[min(s['bbox'][0] for s in spans),min(s['bbox'][1] for s in spans),max(s['bbox'][2] for s in spans),max(s['bbox'][3] for s in spans)]})
        for start in range(0,len(thumbs),6):
            subset=thumbs[start:start+6];w=max(i.width for i in subset);h=max(i.height for i in subset)
            sheet=Image.new('RGB',(3*w,2*(h+24)),'#d9dee3');draw=ImageDraw.Draw(sheet)
            for j,im in enumerate(subset):
                x=(j%3)*w;y=(j//3)*(h+24);sheet.paste(im,(x,y+24));draw.text((x+8,y+5),f'{name} - page {start+j+1}',fill='black')
            sheet.save(R/f'{name}_contact_{start//6+1}.png')
        if shutil.which('pdffonts'):
            r=subprocess.run(['pdffonts',str(P/(name+'.pdf'))],capture_output=True,text=True)
            (R/(name+'_fonts.txt')).write_text(r.stdout+r.stderr)
        report['variants'][name]={'pages':len(doc),'paper_points':list(doc[0].rect),'critical_latex_warnings':warnings,'all_fonts_embedded':all(v['embedded'] for v in fonts.values()),'type3_fonts':[v for v in fonts.values() if v['type']=='Type3'],'fonts':list(fonts.values()),'outside_page_text':bounds,'page_details':pages,'pdf_sha256':sha(P/(name+'.pdf'))}
    report['passed']=not report['missing_bibliography_keys'] and all(report['original_supplied_asset_hashes_match'].values()) and all(not v['critical_latex_warnings'] and v['all_fonts_embedded'] and not v['type3_fonts'] and not v['outside_page_text'] for v in report['variants'].values())
    (P/'verification_current.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='variants'},indent=2))
    print({k:{f:v[f] for f in ['pages','critical_latex_warnings','all_fonts_embedded','outside_page_text']} for k,v in report['variants'].items()})
    if not report['passed']:raise SystemExit('Verification requires attention')
if __name__=='__main__':main()
