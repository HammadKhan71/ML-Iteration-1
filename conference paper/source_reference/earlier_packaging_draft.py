"""Build the submission presentation from existing, frozen experiment artifacts.

Run from any directory: python "conference paper/build_package.py".
This script never trains a model or reruns the final evaluation.
"""
from pathlib import Path
import hashlib, json, shutil, subprocess, sys, zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pymupdf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FINAL = ROOT / 'phase2/results/final'
for name in ['figures', 'diagrams', 'tables', 'evidence', 'review', 'source_reference']:
    (HERE/name).mkdir(exist_ok=True)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def copy_evidence():
    for p in FINAL.iterdir():
        if p.is_file() and p.suffix in {'.csv','.json','.jsonl','.sha256','.md'}:
            shutil.copy2(p,HERE/'evidence'/p.name)
    for p in FINAL.glob('Table_*.csv'):
        shutil.copy2(p,HERE/'tables'/p.name)
    shutil.copy2(FINAL/'final_ablation_table.csv', HERE/'tables/final_ablation_table.csv')
    for base in ['report/figures','phase2/results']:
        source=ROOT/base
        for p in source.rglob('*'):
            if p.is_file() and p.suffix.lower() in {'.png','.pdf','.svg'}:
                target=HERE/'figures/all_repository_graphs'/p.relative_to(ROOT)
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(p,target)
    src=Path(r'C:\Users\surface\Downloads\Reliable_Crop_Recommendation_IEEE_Submission.pdf')
    if src.exists():
        shutil.copy2(src,HERE/'source_reference/original_draft.pdf')

STYLE='''skinparam backgroundColor white
skinparam defaultFontName SansSerif
skinparam defaultFontSize 15
skinparam shadowing false
skinparam ArrowColor #34495E
skinparam activity {
  BackgroundColor #F1F5F9
  BorderColor #334E68
  FontColor #142D40
  DiamondBackgroundColor #E2EEF3
  DiamondBorderColor #334E68
}
skinparam roundcorner 8
skinparam dpi 180
'''
DIAGRAMS={
'c1_a_inference':('Contribution 1: observed-feature inference', '''start
:Observed values z[S], mask S\nAssumed variance D[S];
:Apply fitting-only standardization\nConvert variance by scale squared;
:Select class means and\ncovariance submatrices;
if (Observed features available?) then (yes)
  :M4: diagonal covariance\nM7: regularized full covariance\nM8: full covariance + D[S];
  :Cholesky log likelihood\nNormalize with class priors;
else (no)
  :Return fitted class priors;
endif
:Posterior over 22 crops;
stop'''),
'c1_b_training':('Contribution 1: fitting and controlled evaluation', '''start
:Fixed row-identity split;
:990 fitting rows\nFit-only means, scales and class priors;
:Three-fold fitting-only CV\nSeven shrinkage candidates;
:Average macro F1 over five\npredeclared validation conditions;
:Freeze shrinkage = 0.50\nJitter = 1e-8;
:Same corrupted inputs for all models\nTen seeds; 66 conditions;
:Evaluate M4 / M7 / M8 and baselines\nRetain negative covariance findings;
stop'''),
'c2_a_thresholds':('Contribution 2: conformal threshold construction', '''start
:Fixed model and calibration scores\ns[i] = 1 - p(true crop | observation);
if (Mondrian calibration?) then (yes)
  :Group by observed-feature count\n0-2 / 3-4 / 5-7;
else (global)
  :Use one global calibration pool;
endif
:Compute support n\nk = ceil((n+1)(1-alpha));
if (Unsupported group or k > n?) then (yes)
  :Threshold = infinity\nFull set of 22 labels;
else (no)
  :Threshold = kth score\nInclude score ties;
endif
:Return labels with score <= threshold\nPreserve empty and multiple-label sets;
stop'''),
'c2_b_terminal':('Contribution 2: independent terminal calibration', '''start
:242 development rows\nChoose policy and provisional thresholds;
:Freeze model, actions, budget\nStopping and provisional thresholds;
:528 final calibration rows\nRun frozen acquisition to termination;
:Fit thresholds from terminal scores\nOne score per original row;
:440 test rows\nRun identical frozen acquisition;
:Apply final thresholds after stopping;
:Report terminal coverage and set size\nNo threshold feedback into decisions;
stop'''),
'c3_a_utility':('Contribution 3: guarded acquisition objective', '''start
:Public state: readings, mask\nNoise assumptions, budget, history;
:Enumerate affordable actions\nSingle tests or permitted NPK bundle;
:Draw 100 prospective joint readings\nPosterior-weighted Gaussian conditionals;
:Predict provisional sets for\neach hypothetical measurement;
:Guarded loss = set cardinality\nEmpty-set loss = 23;
:Utility = expected loss reduction\ndivided by incremental action cost;
if (Positive maximum utility?) then (yes)
  :Choose action with stable tie-breaking;
else (no)
  :Return STOP;
endif
stop'''),
'c3_b_episode':('Contribution 3: sequential measurement episode', '''start
:Initially observe temperature\nHumidity and rainfall;
while (Continue acquisition?) is (yes)
  :Compute posterior and provisional set;
  if (Confidence >= 0.8 with nonempty set\nor budget/actions exhausted?) then (yes)
    :STOP;
    break
  endif
  :Evaluate guarded action utilities;
  if (No positive utility?) then (yes)
    :STOP;
    break
  endif
  :Buy selected hidden measurements\nCharge only newly revealed features;
  :Update public state and history;
endwhile (no)
:Return point prediction and\nindependently calibrated terminal set;
stop'''),
}

def diagrams():
    jar=HERE/'tools/plantuml.jar'
    if not jar.exists():
        raise FileNotFoundError('Place PlantUML 1.2025.10 at tools/plantuml.jar')
    for name,(_,body) in DIAGRAMS.items():
        (HERE/'diagrams'/f'{name}.puml').write_text('@startuml\n'+STYLE+body+'\n@enduml\n',encoding='utf-8')
    for kind in ['svg','png']:
        subprocess.run(['java','-Djava.awt.headless=true','-jar',str(jar),f'-t{kind}',str(HERE/'diagrams/*.puml')],check=True,capture_output=True)
    for p in (HERE/'diagrams').glob('*.svg'):
        svg=pymupdf.open(p)
        p.with_suffix('.pdf').write_bytes(svg.convert_to_pdf())

def plots_and_tables():
    a=pd.read_csv(FINAL/'Table_A_robust_classification.csv')
    b=pd.read_csv(FINAL/'Table_B_conformal_reliability.csv')
    c=pd.read_csv(FINAL/'Table_C_adaptive_acquisition.csv')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    palette=['#9AA4AF','#366B8C','#248B80','#DF8B35']
    fig,ax=plt.subplots(figsize=(6.5,3.25),layout='constrained')
    x=np.arange(3); w=.19
    for i,(idx,label) in enumerate([(0,'EGNB + median'),(2,'M4: marginal'),(3,'M7: covariance'),(4,'M8: noise-aware')]):
        vals=a.iloc[idx][['clean_f1','missing_input_f1','noisy_input_f1']].to_numpy(float)
        bars=ax.bar(x+(i-1.5)*w,vals,w,label=label,color=palette[i])
        ax.bar_label(bars,fmt='%.3f',fontsize=7,rotation=90,padding=3)
    ax.set(xticks=x,xticklabels=['Clean','Missing inputs','Noisy inputs'],ylabel='Macro F1',ylim=(0,1.16))
    ax.legend(ncol=2,loc='lower left',fontsize=8); ax.grid(axis='y',alpha=.15); ax.set_axisbelow(True)
    savefig(fig,'classification')
    fig,axs=plt.subplots(1,2,figsize=(6.5,3.1),layout='constrained')
    for i,m in enumerate(['M4','M7','M8']):
        q=b[b.model.str.startswith(m)]
        axs[0].plot(['Global','Mondrian'],q.final_coverage*100,'o-',label=m,color=palette[i+1])
        axs[1].plot(['Global','Mondrian'],q.mean_set_size,'o-',color=palette[i+1])
    axs[0].axhline(95,color='#667085',ls='--',lw=1,label='95% target')
    axs[0].set(ylabel='Empirical coverage (%)',ylim=(94.9,96.1));axs[0].legend(fontsize=7)
    axs[1].set(ylabel='Mean labels per set',ylim=(2.1,3.9))
    for ax in axs:ax.grid(axis='y',alpha=.15)
    savefig(fig,'reliability')
    names=['Full','Weather only','Random','Cheapest','Fixed order','Static','Entropy','Conformal','Proposed']
    fig,ax=plt.subplots(figsize=(6.5,3.4),layout='constrained')
    offsets={'A0':(-32,-18),'A1':(9,-2),'A2':(8,-18),'A3':(10,-5),'A4':(8,8),'A5':(-20,9),'A6':(-42,15),'A7':(8,4),'A8':(8,-5)}
    for i,r in c.iterrows():
        color='#DF8B35' if r.policy=='A8' else ('#248B80' if r.policy=='A6' else '#366B8C')
        ax.errorbar(r.mean_cost,r.accuracy*100,xerr=[[r.mean_cost-r.cost_lo],[r.cost_hi-r.mean_cost]],yerr=[[100*(r.accuracy-r.accuracy_lo)],[100*(r.accuracy_hi-r.accuracy)]],fmt='o',color=color,capsize=2,elinewidth=.8)
        ax.annotate(names[i],(r.mean_cost,100*r.accuracy),xytext=offsets[r.policy],textcoords='offset points',fontsize=8,color=color)
    ax.set(xlabel='Mean acquisition cost (synthetic relative units)',ylabel='Point accuracy (%)',xlim=(-.5,12),ylim=(81,102))
    ax.grid(alpha=.15);savefig(fig,'acquisition')
    # Tables are generated directly from frozen CSVs; no hand-entered results.
    lines=[r'\begin{tabular}{lrrr}\toprule Model & Clean & Missing & Noisy\\\midrule']
    for i,label in [(0,'EGNB + median'),(1,'Median baseline (same pipeline)'),(2,'M4: diagonal marginal'),(3,'M7: full marginal'),(4,'M8: noise-aware')]:
        r=a.iloc[i];lines.append(f'{label} & {r.clean_f1:.4f} & {r.missing_input_f1:.4f} & {r.noisy_input_f1:.4f}'+r'\\')
    lines.append(r'\bottomrule\end{tabular}');(HERE/'tables/classification.tex').write_text('\n'.join(lines))
    lines=[r'\begin{tabular}{llrrr}\toprule Model & Method & Coverage & Size & Empty\\\midrule']
    for _,r in b.iterrows():lines.append(f'{r.model[:2]} & {r.method.title()} & {100*r.final_coverage:.2f}\\% & {r.mean_set_size:.3f} & {100*r.empty_rate:.2f}\\%'+r'\\')
    lines.append(r'\bottomrule\end{tabular}');(HERE/'tables/reliability.tex').write_text('\n'.join(lines))
    lines=[r'\begin{tabular}{lrrrr}\toprule Policy & Accuracy & Coverage & Size & Cost\\\midrule']
    for i,r in c.iterrows():lines.append(f'{r.policy}: {names[i]} & {100*r.accuracy:.2f}\\% & {100*r.coverage:.2f}\\% & {r.mean_set_size:.3f} & {r.mean_cost:.3f}'+r'\\')
    lines.append(r'\bottomrule\end{tabular}');(HERE/'tables/acquisition.tex').write_text('\n'.join(lines))
    ab=pd.read_csv(FINAL/'final_ablation_table.csv');ab=ab[(ab.scenario=='noisy')&(ab.target==.95)&(ab.terminal_method=='global')]
    lines=[r'\begin{tabular}{llrrr}\toprule Model & Objective & Accuracy & Coverage & Cost\\\midrule']
    for _,r in ab.iterrows():lines.append(f'{r.model[:2]} & {r.method.title()} & {100*r.accuracy:.2f}\\% & {100*r.coverage:.2f}\\% & {r.mean_cost:.3f}'+r'\\')
    lines.append(r'\bottomrule\end{tabular}');(HERE/'tables/ablation.tex').write_text('\n'.join(lines))

def savefig(fig,name):
    for ext in ['pdf','png']:fig.savefig(HERE/'figures'/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)

def supplement():
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Image,PageBreak
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.pagesizes import A4
    from PIL import Image as PI
    styles=getSampleStyleSheet();story=[]
    items=[(p,DIAGRAMS[p.stem][0], 'PlantUML schematic; conceptual workflow, not an empirical result.') for p in sorted((HERE/'diagrams').glob('*.png'))]
    items += [(p,p.stem.replace('_',' '),'Original frozen final-result graph. Source: phase2/results/final/figures/'+p.name) for p in sorted((FINAL/'figures').glob('*.png'))]
    for i,(p,title,source) in enumerate(items):
        story += [Paragraph('Supplementary Visual Atlas',styles['Title']),Paragraph(title,styles['Heading2']),Paragraph(source,styles['Normal']),Spacer(1,18)]
        with PI.open(p) as im:w,h=im.size
        ratio=min(490/w,620/h);story.append(Image(str(p),width=w*ratio,height=h*ratio))
        if i<len(items)-1:story.append(PageBreak())
    def footer(canvas,doc):
        canvas.setFont('Helvetica',8);canvas.drawString(42,23,'Reliable Crop Recommendation | Supplementary material');canvas.drawRightString(550,23,str(doc.page))
    SimpleDocTemplate(str(HERE/'Supplementary_Visual_Atlas.pdf'),pagesize=A4,rightMargin=42,leftMargin=42,topMargin=38,bottomMargin=38).build(story,onFirstPage=footer,onLaterPages=footer)

def verify():
    sys.path.insert(0,str(ROOT))
    from phase2.src.final_evaluation import verify_freeze
    frozen=verify_freeze(FINAL/'freeze_manifest.json',ROOT)
    a=pd.read_csv(FINAL/'Table_A_robust_classification.csv');b=pd.read_csv(FINAL/'Table_B_conformal_reliability.csv');c=pd.read_csv(FINAL/'Table_C_adaptive_acquisition.csv')
    assertions={'all_67_frozen_inputs_match':len(frozen['hashes'])==67,'dataset_hash_matches':digest(ROOT/'phase2/data/Crop_recommendation.csv')=='54a5a6e5408668e668667efc50de2fc867c1b875e0431b4f54dd331b0a109a4e', 'noise_f1_rounded':round(a.iloc[4].noisy_input_f1,4)==.9213,'M8_coverage_rounded':round(b.iloc[4].final_coverage*100,2)==95.73,'A8_accuracy':float(c[c.policy=='A8'].accuracy.iloc[0])==.9,'diagram_count':len(list((HERE/'diagrams').glob('*.puml')))==6}
    allpages=[]
    for filename in ['Reliable_Crop_Recommendation_Conference.pdf','Supplementary_Visual_Atlas.pdf']:
        doc=pymupdf.open(HERE/filename);sub=HERE/'review'/Path(filename).stem;sub.mkdir(exist_ok=True)
        for i,p in enumerate(doc):
            p.get_pixmap(matrix=pymupdf.Matrix(1.1,1.1)).save(sub/f'page_{i+1:02}.png')
            allpages.append({'file':filename,'page':i+1,'characters':len(p.get_text())})
        if filename.startswith('Reliable'):
            text='\n'.join(p.get_text() for p in doc)
            assertions['no_unresolved_citations']='[?]' not in text and '??' not in text
            assertions['all_sections_present']=all(s in text for s in ['INTRODUCTION','RELATED WORK','RESEARCH GAP','PROPOSED METHODOLOGY','EXPERIMENTAL SETUP','RESULTS AND EVALUATION','DISCUSSION','LIMITATIONS','CONCLUSION','REFERENCES'])
    out={'checks':assertions,'passed':all(assertions.values()),'pages':allpages,'freeze_sha256':digest(FINAL/'freeze_manifest.json'),'note':'Presentation verification only; final experiments were not rerun. Historical test exposure remains disclosed.'}
    (HERE/'evidence/presentation_verification.json').write_text(json.dumps(out,indent=2))
    if not out['passed']:raise AssertionError(out)
    print(json.dumps(out,indent=2))

def archive_reproduction():
    # Complete numerical replication artifacts; omit dashboard binaries/vendor code.
    targets=['src','configs','data','models','outputs','phase2/src','phase2/configs','phase2/data','phase2/models','phase2/results','phase2/tests','phase2/experiments']
    loose=['requirements.txt','run_experiment.py','README.md','phase2/__init__.py','phase2/requirements.txt','phase2/run_foundation.py','phase2/RESEARCH_PROTOCOL.md','phase2/RESEARCH_REGISTRY.json']
    with zipfile.ZipFile(HERE/'Reproducibility_Code_and_Results.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for rel in targets:
            for p in (ROOT/rel).rglob('*'):
                if p.is_file() and '__pycache__' not in p.parts:z.write(p,p.relative_to(ROOT).as_posix())
        for rel in loose:z.write(ROOT/rel,rel)
    manifest={p.relative_to(HERE).as_posix():digest(p) for p in HERE.rglob('*') if p.is_file() and p.name!='package_manifest.json' and 'review' not in p.relative_to(HERE).parts}
    (HERE/'package_manifest.json').write_text(json.dumps(manifest,indent=2))

if __name__=='__main__':
    copy_evidence();diagrams();plots_and_tables();supplement()
    for _ in range(2):
        result=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','Reliable_Crop_Recommendation_Conference.tex'],cwd=HERE,capture_output=True,text=True)
        (HERE/'review/latex_build_output.txt').write_text(result.stdout+result.stderr,encoding='utf-8')
        if result.returncode:raise RuntimeError(result.stdout[-5000:])
    verify()
    if '--archive' in sys.argv:archive_reproduction()
