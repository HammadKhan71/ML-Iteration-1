"""Author IEEE LaTeX from the retained manuscript and frozen CSV summaries."""
from pathlib import Path
import json,re
import pandas as pd
R=Path(__file__).resolve().parent
source=json.loads((R/'source_content.json').read_text())
keys=['sawant2026','angelopoulos2022','shim2018','li2021','guo2017','bishop2006','rubin1976','ingle','pedregosa2011','efron1979','holm1979','harris2020','virtanen2020']
def esc(t):
 t=t.replace('−','-').replace('–','--').replace('—','---').replace('’',"'").replace('“','``').replace('”',"''")
 t=''.join({'&':r'\&','%':r'\%','_':r'\_','#':r'\#','$':r'\$','{':r'\{','}':r'\}','^':r'\textasciicircum{}','~':r'\textasciitilde{}'}.get(c,c) for c in t)
 t=t.replace('[6, Sec. 2.3]',r'\cite[Sec.~2.3]{bishop2006}')
 t=re.sub(r'\[(\d+)\]',lambda m:r'\cite{'+keys[int(m[1])-1]+'}',t)
 # Accurate mathematical forms for compact constants embedded in prose.
 t=re.sub(r'(?<![A-Za-z0-9])([0-9a-f]{64})(?![A-Za-z0-9])',lambda m:r'\nolinkurl{'+m[1]+'}',t)
 t=t.replace('10-8',r'$10^{-8}$').replace('10\\textasciicircum{}-8',r'$10^{-8}$')
 return t

def p(t):
 t=re.sub(r'Its SHA-256 is [0-9a-f]{64}\.', 'Its exact dataset checksum is retained in the supplied reproducibility manifest.',t)
 t=t.replace('within-class off-diagonal correlation','off-diagonal feature correlation')
 t=t.replace('Synthetic mechanisms include MCAR, MAR, MNAR, structured masks, Gaussian measurement error', 'Synthetic mechanisms include missing completely at random (MCAR), missing at random (MAR), missing not at random (MNAR), structured masks, Gaussian measurement error')
 t=t.replace('median and KNN imputation baselines','median and k-nearest-neighbor (KNN) imputation baselines')
 t=t.replace('Bundled NPK draws preserve modeled correlations.','Joint nitrogen-phosphorus-potassium (NPK) draws preserve modeled correlations.')
 return esc(t)+'\n\n'
def fig(name,caption,label,wide=True,width=None):
 env='figure*' if wide else 'figure'
 return r'\begin{'+env+'}[tp]\n'+r'\centering'+'\n'+r'\includegraphics[width='+(('.92\\textwidth' if name=='08_calibration_mismatch.png' else ('.65\\textwidth' if name=='system_architecture_uml.pdf' else '\\textwidth')) if wide else '\\columnwidth')+']{figures/'+name+'}\n'+r'\caption{'+esc(caption)+'}\\label{fig:'+label+'}\n'+r'\end{'+env+'}\n'
def table(caption,headers,rows,label,wide=False):
 env='table*' if wide else 'table'; align='l'+'r'*(len(headers)-1); target=r'\textwidth' if wide else r'\columnwidth'
 text=r'\begin{'+env+'}[tp]\n'+r'\caption{'+esc(caption)+'}\\label{tab:'+label+'}\n'+r'\centering\footnotesize\setlength{\tabcolsep}{3.5pt}'+'\n'+r'\begin{tabular*}{'+target+r'}{@{\extracolsep{\fill}}'+align+'@{}}\\toprule\n'
 text+=' & '.join(r'\textbf{'+esc(x)+'}' for x in headers)+r' \\\midrule'+'\n'
 for row in rows:text+=' & '.join(esc(str(x)) for x in row)+r' \\'+'\n'
 return text+r'\bottomrule\end{tabular*}'+'\n'+r'\end{'+env+'}\n'
A=pd.read_csv(R/'data/Table_A_robust_classification.csv');B=pd.read_csv(R/'data/Table_B_conformal_reliability.csv');C=pd.read_csv(R/'data/Table_C_adaptive_acquisition.csv');D=pd.read_csv(R/'data/final_ablation_table.csv')
model={'Phase2_EGNB':'EGNB*','M2_EGNB_median':'Median*','M4_GNB_marginal':'M4 diagonal','M7_full_marginal':'M7 full','M8_noise_aware':'M8 noise-aware'}
pol=['Full','None','Random','Cheapest','Fixed order','Static','Entropy','Unweighted','Proposed']
tables={
'cost':table('Synthetic relative measurement costs. Full acquisition costs are 4, 11 and 8 for schedules A, B and C.',['Schedule','N / P / K / pH','NPK bundle'],[['A','1 / 1 / 1 / 1','--'],['B','4 / 3 / 3 / 1','--'],['C','4 / 3 / 3 / 1','7']],'cost'),
'split':table('Disjoint Phase 2 data roles with fixed class quotas.',['Partition','Records','Per class'],[['Fitting',990,45],['Development',242,11],['Final calibration',528,24],['Test',440,20]],'split'),
'A':table('Final macro F1. Corruption columns average the declared conditions. EGNB and Median are the same fitted procedure (*).',['Model','Clean','Missing','Noisy'],[[model[r.model]]+[f'{r[k]:.4f}' for k in ['clean_f1','missing_input_f1','noisy_input_f1']] for _,r in A.iterrows()],'robust'),
'B':table('Final 95% prediction sets: 24 matched conditions and ten seeds; 105,600 outcomes per row, 440 original test records. G: global; M: Mondrian.',['Model / method','Cov. (%)','Size','Empty (%)'],[[r.model[:2]+' / '+('G' if r.method=='global' else 'M'),f'{100*r.final_coverage:.2f}',f'{r.mean_set_size:.3f}',f'{100*r.empty_rate:.2f}'] for _,r in B.iterrows()],'conformal'),
'C':table('Noisy acquisition, schedule B, budget 11. All procedures use M8; final terminal calibration is global at 95%. A8 uses a provisional 90% decision objective. Each row represents 1,320 outcomes from 440 original records.',['Policy','Accuracy (%)','Coverage (%)','Mean size','Empty (%)','Mean cost'],[[r.policy+' '+pol[int(r.policy[1:])],f'{100*r.accuracy:.2f}',f'{100*r.coverage:.2f}',f'{r.mean_set_size:.3f}',f'{100*r.empty_rate:.2f}',f'{r.mean_cost:.3f}'] for _,r in C.iterrows()],'acquisition',True),
'D':table('A8 noisy ablations at budget 7, schedule B, global final 95% calibration. Grouping refers to the provisional acquisition objective.',['Model / group','Acc. (%)','Cov. (%)','Cost'],[[r.model[:2]+' / '+r.method,f'{100*r.accuracy:.2f}',f'{100*r.coverage:.2f}',f'{r.mean_cost:.3f}'] for _,r in D[D.scenario=='noisy'].iterrows()],'ablation')}
equations=[
r'''\begin{equation}
 p(c\mid z_S)=\frac{\pi_c\,\mathcal N(z_S;\mu_{c,S},\Sigma_{c,SS}+D_S)}{\sum_{h=1}^{22}\pi_h\,\mathcal N(z_S;\mu_{h,S},\Sigma_{h,SS}+D_S)}.
\label{eq:posterior}\end{equation}
''',
r'''\begin{equation}
\Sigma_c=(1-\lambda)\widehat\Sigma_c+\lambda\operatorname{diag}(\widehat\Sigma_c)+\epsilon I,
\label{eq:shrink}\end{equation}
where $\lambda=0.50$ and $\epsilon=10^{-8}$ in standardized coordinates.
''',
r'''\begin{align}
s_i&=1-p(y_i\mid z_{i,S_i}),\\
k&=\left\lceil(n+1)(1-\alpha)\right\rceil,\qquad
q=\begin{cases}s_{(k)},& k\le n,\\+\infty,& k>n,\end{cases}\\
C_q(z_S)&=\{c:1-p(c\mid z_S)\le q\}.
\label{eq:conformal}\end{align}
''',
r'''\begin{align}
 A_c&=\Sigma_{c,SS}+D_S,\\
 m_{c,J\mid S}&=\mu_{c,J}+\Sigma_{c,JS}A_c^{-1}(z_S-\mu_{c,S}),\\
 V_{c,J\mid S}&=\Sigma_{c,JJ}-\Sigma_{c,JS}A_c^{-1}\Sigma_{c,SJ},\\
 V_{c,\mathrm{future}}&=V_{c,J\mid S}+D_J^{\mathrm{future}}.
\label{eq:conditional}\end{align}
The inverse notation denotes a linear solve in the implementation. The posterior-weighted predictive mixture is
\begin{equation}
 p(\widetilde z_J\mid z_S)=\sum_{c=1}^{22}p(c\mid z_S)\,
 \mathcal N(\widetilde z_J;m_{c,J\mid S},V_{c,\mathrm{future}}).
\end{equation}
''',
r'''\begin{align}
 L(C)&=\begin{cases}|C|,&|C|>0,\\23,&|C|=0,\end{cases}\\
 \widehat U(a)&=\frac{L(C_t)-M^{-1}\sum_{m=1}^{M}L(C_{t+1}^{(m,a)})}{\operatorname{cost}(a)},
 \qquad M=100.
\label{eq:utility}\end{align}
''']
header=r'''\RequirePackage[T1]{fontenc}
\documentclass[conference]{IEEEtran}
\usepackage{amsmath,amssymb,graphicx,booktabs,array,cite,url}
\usepackage{microtype}
\usepackage{placeins}
\setcounter{dbltopnumber}{2}
\renewcommand{\dbltopfraction}{0.85}
\usepackage[hidelinks]{hyperref}
\hypersetup{pdftitle={Robust Machine Learning for Crop Recommendation with Conformal Prediction and Cost-Aware Feature Acquisition},pdfauthor={Hunain Shahid and Hammad Ullah Khan}}
\graphicspath{{figures/}}
\newcommand{\method}{\textsc{Terra}}
% The centered heading is a requested presentation variant, not the default
% IEEE conference abstract. Set \CenteredAbstract=0 for the submission layout.
\providecommand{\CenteredAbstract}{1}
\ifnum\CenteredAbstract=1
\renewenvironment{abstract}{\par\small\normalfont
 {\centering\bfseries Abstract\par}\smallskip\noindent\ignorespaces}
 {\par\normalfont\normalsize}
\fi
\begin{document}
\title{Robust Machine Learning for Crop Recommendation with Conformal Prediction and Cost-Aware Feature Acquisition}
\author{\IEEEauthorblockN{Hunain Shahid\IEEEauthorrefmark{1} and Hammad Ullah Khan\IEEEauthorrefmark{2}}
\IEEEauthorblockA{Department of Artificial Intelligence and Data Science\\
FAST National University of Computer and Emerging Sciences, Islamabad, Pakistan\\
\IEEEauthorrefmark{1}24I-0127 \qquad \IEEEauthorrefmark{2}24I-2539}}
\maketitle
'''
# The author affiliation is provided by the user; no invented email or ORCID.
parts=[header];eq=0;current='';sub=''
for i,item in enumerate(source):
 kind=item['kind'];text=item.get('text','')
 if kind=='abstract':parts.append('\\begin{abstract}\n'+esc(text)+'\n\\end{abstract}\n')
 elif kind=='keywords':parts.append('\\begin{IEEEkeywords}\n'+esc(text)+'\n\\end{IEEEkeywords}\n')
 elif kind=='heading':
  if text=='References':break
  current=re.sub(r'^[IVX]+\.\s*','',text);sub=''
  if current=='Discussion':parts.append('')
  parts.append('\\section{'+esc(current)+'}\n')
 elif kind=='subheading':sub=re.sub(r'^[A-Z]\.\s*','',text);parts.append('\\subsection{'+esc(sub)+'}\n')
 elif kind=='paragraph':parts.append(p(text))
 elif kind=='equation':parts.append(equations[eq]);eq+=1
 elif kind=='table':
  parts.append(tables[item['table']])
  if item['table']=='A':parts.append(r'Table~\ref{tab:robust} and Fig.~\ref{fig:01} compare clean-input performance with the declared missing and noisy stress families.'+'\n\n')
  if item['table']=='B':parts.append(r'Table~\ref{tab:conformal} and Fig.~\ref{fig:conformal} separate coverage, efficiency and empty outputs. Figure~\ref{fig:08} shows why the calibration condition must also be reported.'+'\n\n')
  if item['table']=='C':parts.append(r'Table~\ref{tab:acquisition} presents the common-budget operating points. Figure~\ref{fig:intervals} adds the saved endpoint intervals; Fig.~\ref{fig:09} displays the wider budget frontier.'+'\n\n')
  if item['table']=='D':parts.append(r'Table~\ref{tab:ablation} and Fig.~\ref{fig:ablation} expose condition-dependent component effects. Figure~\ref{fig:profile} provides the purchase and set-composition context for interpreting low expenditure.'+'\n\n')
 elif kind=='algorithm':
  parts.append(r'Figure~\ref{fig:acquisitionflow} shows the public-state loop, guarded stopping checks and purchase order.'+'\n\n')
  parts.append(fig('acquisition_flow_uml.pdf','Acquisition activity diagram. Ordinary policies use only public observations; cost is charged before a selected reading is revealed. Empty prediction sets never satisfy a successful confidence stop.','acquisitionflow',False))
 elif kind=='figure':
  filename=item.get('file',item.get('path',item.get('image','')))
  # Resolve original source schema explicitly below.
  filenames=['01_robust_classification.png','08_calibration_mismatch.png','09_accuracy_cost.png']
  filename=filenames[['Robust classification','Conformal reliability','Accuracy-cost frontiers and failures'].index(sub)]
  if sub=='Robust classification':filename='robustness_summary.pdf'
  captions={'robustness_summary.pdf':'Final robustness summary replotted directly from the saved Table A CSV. Missing and noisy columns use the declared condition averages; the clean score is shown for context, not as evidence of additional improvement.',filenames[0]:'Original Phase 2 robustness figure from the frozen results folder. Conditions and seeds reuse 440 original test records; macro F1 is not farm yield.',filenames[1]:'Original Phase 2 matched-versus-mismatched calibration figure. The plotted perturbations are synthetic stress tests. A clean threshold need not remain reliable under a changed observation mechanism.',filenames[2]:'Original Phase 2 accuracy-cost figure across the declared discrete budgets. Connecting lines are visual guides, not continuous optimization trajectories; costs are synthetic units.'}
  parts.append(fig(filename,captions[filename],('01' if filename=='robustness_summary.pdf' else filename[:2])))
 # Insert substantive expansions once, at the ends of relevant original sections.
 nextitem=source[i+1] if i+1<len(source) else {};nextkind=nextitem.get('kind');nexttext=nextitem.get('text','')
 if current=='Introduction' and nextkind=='heading':
  parts.append(p('This paper separates three forms of evidence: point prediction quality, reliability of a returned set, and the expenditure required to obtain its inputs. A method can improve one while worsening another. In particular, a calibrated terminal set can be reliable even when its underlying argmax classifier is weaker, and a low-cost policy can appear efficient simply because it frequently declines to purchase measurements. The evaluation therefore reports these endpoints together and preserves unfavorable comparisons.'))
 if current=='Related Work' and nextkind=='heading':
  parts.append(table('Positioning of the study. Prior methods are methodological references; no unimplemented prior system is presented as an experimentally evaluated baseline.',['Work / family','Primary focus','Role in this study'],[['Sawant et al. [1]','IoT and crop classification','Reproduced tabular baseline'],['Conformal methods [2]','Prediction-set coverage','Finite-sample score calibration'],['Shim et al. [3]','Learned acquisition agent','Related acquisition paradigm'],['Li and Oliva [4]','Generative acquisition surrogate','Related model-based planning'],['Guo et al. [5]','Probability calibration','Optional development sensitivity'],['This study','Robust sets and soil-test costs','Explicit Gaussian, guarded objective']],'position',True))
  parts.append(p('The resulting contribution is deliberately narrower than a universal claim of algorithmic novelty. The established tools are assembled into an inspectable agricultural measurement procedure and evaluated under a protected calibration design. Its distinctive question is whether a one-step conformal ambiguity objective remains useful after cost normalization and realistic stopping constraints. The negative entropy comparison is therefore central evidence, rather than a result to omit.'))
 if current=='Research Gap and Problem Formulation' and nextkind=='heading':
  parts.append('\\subsection{Public state, feasible actions and objectives}\n')
  parts.append(r'''Let $r_t\in\{0,1\}^7$ denote the observation mask. An ordinary policy receives only
\begin{equation}
 s_t=(r_t,z_{S_t},D_{S_t},D^{\mathrm{future}},b_t,H_t),
\end{equation}
where $H_t$ is the public purchase history. An action $a$ reveals a nonempty set $J(a)\setminus S_t$ and is feasible only if its declared cost does not exceed $b_t$. The hidden class $y$ and latent values outside $S_t$ belong to the simulator, not the policy interface. The terminal point prediction is $\widehat y=\arg\max_c p(c\mid z_{S_T})$.

''')
  parts.append(p('A budget bound constrains expenditure, not prediction error. Similarly, target set coverage constrains neither the argmax accuracy nor the number of measurements acquired. Our practical research question is consequently multi-criteria: under the same observations and cost model, how do frozen procedures trade point accuracy, terminal set coverage, set cardinality and mean expenditure? The guarded objective is a computationally tractable surrogate for that question, not a proven optimal solution to it.'))
 if current=='Proposed Methodology' and sub=='Corruption and observation models' and nextkind=='subheading':
  parts.append(p('Exact Gaussian marginalization is exact with respect to the fitted feature distribution, not necessarily with respect to the joint distribution of missingness and crop labels. Let R denote the observation pattern. The implemented score estimates p(y given x_S), whereas informative missingness can require p(y given x_S, R). If R depends on unobserved nutrient values, its occurrence can itself carry class information. The MNAR stress test exposes this distinction; no missingness model is fitted to erase it.'))
 if current=='Proposed Methodology' and sub=='Independent terminal calibration' and nextkind=='subheading':
  parts.append(p('This separation prevents a feedback loop in which final calibration data are used to redesign the policy that generated their scores. Replacing the intermediate thresholds with final thresholds would change action choices and stopping, thereby defining a different terminal distribution. A valid handoff therefore freezes both the policy and its provisional scoring machinery before terminal calibration. Reporting a calibrated terminal set does not retroactively validate every intermediate set along a trace.'))
 if current=='Proposed Methodology' and sub=='Independent terminal calibration' and nextkind=='subheading':
  parts.append(r'Figure~\ref{fig:terminalcalibration} makes the temporal separation explicit: terminal thresholds are applied only after acquisition has stopped.'+'\n\n')
  parts.append(fig('terminal_calibration_uml.pdf','Freeze and terminal-calibration sequence. The same frozen procedure runs on calibration and test records. Only terminal scoring uses the final threshold; it cannot alter earlier measurement choices.','terminalcalibration'))
 if current=='Proposed Methodology' and nextkind=='heading':
  parts.append(r'Figure~\ref{fig:architecture} summarizes information flow and the separation between decision aids and final terminal calibration.'+'\n\n')
  parts.append(fig('system_architecture_uml.pdf','Architecture of the frozen procedure. Only purchased values enter the public state. The terminal calibration branch is separate from the provisional decision loop. This is an explanatory schematic, not an experimental result.','architecture'))
  parts.append('\\subsection{Computational structure and acquisition safeguards}\n')
  parts.append(p('For K classes and d observed features, a fresh full-covariance likelihood requires class-wise factorizations, with dense cubic dependence on the mask size and quadratic solves. Here K is 22 and d is at most seven. Mask- and noise-specific caching and batched posterior evaluation make repeated candidate scoring practical on CPU. A decision evaluates at most the remaining individual soil actions and any feasible bundle, with M prospective outcomes per action. The measured runtime includes the implemented caching behavior; it should not be extrapolated to hundreds of features or expensive field instruments.'))
  parts.append(p('The simulator enforces atomic purchases: an unaffordable action cannot partially reveal readings, cost cannot become negative, and already acquired features cannot be repurchased. Bundle overlap is charged only for the newly revealed portion under the predeclared rule. Deterministic tie-breaking makes replay independent of incidental container ordering. These safeguards matter because an acquisition advantage would otherwise be confounded by inconsistent measurement realizations, duplicate charges or accidental access to latent values.'))
 if current=='Experimental Setup' and nextkind=='heading':
  parts.append('\\subsection{Interpretation of coverage and efficiency endpoints}\n')
  parts.append(r'''For $N$ evaluated outcomes, the main set metrics are
\begin{align}
\widehat{\operatorname{cov}}&=N^{-1}\sum_{i=1}^{N}\mathbf1\{y_i\in C_i\},\\
\overline{|C|}&=N^{-1}\sum_{i=1}^{N}|C_i|,\\
\widehat{\operatorname{abstain}}&=N^{-1}\sum_{i=1}^{N}\mathbf1\{|C_i|\ne1\}.
\end{align}
Singleton accuracy uses only outcomes with $|C_i|=1$ in its denominator. It is undefined when no singleton is returned, and is not silently replaced by zero or one.

''')
  parts.append(p('Macro F1 gives each crop equal weight and is appropriate for exposing class-level degradation, while accuracy remains the direct point-decision endpoint for acquisition. Coverage must be read alongside cardinality and abstention: a full 22-label set can cover every record without identifying a useful crop. Negative log-likelihood penalizes confidently wrong probabilities; the multiclass Brier score uses squared probability error, and expected calibration error summarizes binned confidence agreement. None is interchangeable with finite-sample conformal calibration.'))
  parts.append(table('Endpoint definitions and interpretation. All rates retain their relevant denominator.',['Endpoint','Denominator / meaning'],[['Point accuracy','All evaluated outcomes'],['Set coverage','All outcomes; true label included'],['Empty-set rate','All outcomes; no label returned'],['Singleton accuracy','Only singleton outcomes'],['Abstention','All outcomes; size is not one'],['Mean cost','Actual expenditure per episode']],'metrics'))
 if current=='Results and Evaluation' and sub=='Conformal reliability' and kind=='table':
  parts.append(fig('conformal_summary.pdf','Matched final 95% conformal summaries replotted directly from the saved conformal-reliability CSV. Coverage axes are deliberately zoomed and show the target; size and empty rates are shown separately. No error bars are reconstructed from aggregate counts.','conformal'))
 if current=='Results and Evaluation' and sub=='Adaptive measurement acquisition' and nextkind=='subheading':
  parts.append(fig('policy_intervals.pdf','Primary noisy budget-11 policy comparison with saved 95% conditional record-cluster bootstrap intervals. Intervals apply to individual endpoints, not paired differences; overlapping intervals are not a significance test. The dashed line denotes 95% terminal coverage.','intervals'))
  parts.append(p('The saved marginal accuracy interval is 87.95% to 92.05% for A8 and 94.77% to 97.35% for A6 in this cell. Corresponding terminal coverage intervals are 94.62% to 97.20% and 95.76% to 98.11%. These conditional intervals make the central distinction explicit: A8 preserves plausible-label coverage while delivering a weaker point prediction. They are not obtained by treating 1,320 repeated outcomes as independent farms, and they should not be subtracted to construct a paired contrast interval.'))
 if current=='Results and Evaluation' and sub=='Accuracy-cost frontiers and failures' and nextkind=='subheading':
  parts.append(fig('purchase_and_set_profile.pdf','Purchase and final-set composition from the primary noisy budget-11 table. A8 purchases nothing in 84.02% of episodes. Multi-label rates are derived as one minus empty, singleton and full-set rates; the full-set component is zero in this cell.','profile'))
  parts.append(p('The purchase profile provides a concrete explanation for near-zero mean expenditure. A8 has a zero-cost fraction of 84.02%, versus 67.05% for entropy and 100% for no acquisition. Its final singleton rate is 78.48%, compared with 96.89% for entropy. Thus the proposed policy is cheap partly because it stops earlier, and its terminal calibrated output more often retains multiple labels. A no-purchase episode is not automatically a failure, but it cannot be counted as evidence that the policy found an inexpensive informative soil test.'))
 if current=='Results and Evaluation' and sub=='Component ablations' and nextkind=='heading':
  parts.append(fig('acquisition_ablation.pdf','A8 component sensitivities at budget 7, replotted from the saved ablation table. G denotes global and M Mondrian provisional decisions; every terminal threshold here is global at 95%. Clean and noisy cells are distinct experimental conditions.','ablation'))
  parts.append(p('The clean ablation has a different ordering from the noisy cell. M4/global attains 99.09% point accuracy at mean cost 0.991, whereas M8/global attains 98.64% at 1.021. Under noisy measurements, M8/global reaches 90.00% at 0.339, compared with M4/global at 83.94% and 0.095. These are saved operating points under a common budget cap, not evidence of equal realized expenditure. The figures therefore support a conditional noise-modeling benefit and reject a blanket claim that the more elaborate model is always preferable.'))
 if current=='Discussion' and nextkind=='heading':
  parts.append('\\subsection{Practical meaning of the trade-off}\n')
  parts.append(p('For an application that can present several crops to an agronomist, a low-cost set-valued output may be useful even when its top-ranked crop is less accurate. For an application that automatically selects one crop, the entropy policy or full acquisition is more attractive in the primary noisy comparison. The decision criterion must be declared before selecting a result: optimizing purchase cost after seeing a weak accuracy outcome would change the research question. This study reports the operating points rather than assigning an unsupported monetary value to a missed crop.'))
  parts.append(p('The empty-set guard addresses one pathology but not every decision failure. A loss of 23 makes an empty set unattractive, while any nonempty singleton has loss one regardless of whether its label is correct. Since ordinary utilities cannot inspect the true label, a concentrated but misspecified posterior can make further measurement appear unnecessary. A longer-horizon or error-sensitive loss may help, but evaluating such a change on the same test outcomes would be exploratory and would require new independent confirmation.'))
  parts.append('\\subsection{Research hypotheses and scope of support}\n')
  parts.append(p('H1 is mixed because marginalization and explicit noise improve their targeted stress families, while full covariance alone does not consistently outperform the diagonal model. H2 is mixed because matched aggregate coverage is close to nominal and M8 improves average set efficiency, yet observation-count grouping is not uniformly better and mismatch is damaging. H3 is mixed because A8 improves on no acquisition at low cost but sacrifices substantial accuracy relative to entropy. The contributions are therefore the implemented and evaluated reliability framework, its interpretable trade-offs, and the documented limits of its proposed objective.'))
 if current=='Limitations and Threats to Validity' and nextkind=='heading':
  parts.append('\\subsection{Evidence available for independent reproduction}\n')
  parts.append(p('The manuscript tables and added plots can be regenerated from the supplied frozen CSV summaries without rerunning any final experiment. Three original result-folder graphs are retained unchanged; further plots are vector renderings of those saved tables. The accompanying provenance manifest records their input files. Rebuilding a figure is distinct from reproducing the model evaluation: a full scientific reproduction additionally needs the exact raw CSV, recorded split, model artifacts, scenario configurations and row-level outputs.'))
  parts.append(p('The reproducibility record distinguishes numerical evaluation from presentation. Scientific routines, scenario configurations and automated tests are stored separately from the dashboard and manuscript generators. Each figure can be traced either to an original final-result image or to a specific aggregate CSV. A full independent replication should also inspect row-level outcome alignment, calibration support and access chronology; agreement with a summary table alone cannot establish that the full learning and calibration procedure was reproduced. No new final-test outcome is introduced by the additional visualizations in this paper.'))
parts.append('\\FloatBarrier\n\\IEEEtriggeratref{7}\n\\bibliographystyle{IEEEtran}\n\\bibliography{references}\n\\end{document}\n')
(R/'main.tex').write_text('\n'.join(parts))
print('Wrote IEEE manuscript:',len(''.join(parts).split()),'approximate LaTeX words')
