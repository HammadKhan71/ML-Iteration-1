"""Replot only saved final aggregates; no model fitting or evaluation."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
ROOT=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.bbox':'tight'})
colors=['#41638b','#26877e','#c26c41']; paths={}
def save(fig,name,source):
 fig.savefig(ROOT/'figures'/f'{name}.pdf');fig.savefig(ROOT/'figures'/f'{name}.png',dpi=240);plt.close(fig);paths[name]=source
b=pd.read_csv(ROOT/'data/Table_B_conformal_reliability.csv')
x=np.arange(3);fig,axs=plt.subplots(1,3,figsize=(7.05,2.35))
for ax,col,mult,title in zip(axs,['final_coverage','mean_set_size','empty_rate'],[100,1,100],['(a) Empirical coverage (%)','(b) Mean set size','(c) Empty-set rate (%)']):
 for j,method in enumerate(['global','mondrian']):
  vals=b[b.method==method][col].to_numpy()*mult
  ax.bar(x+(j-.5)*.32,vals,.31,color=colors[j],label=method.title())
 ax.set_xticks(x,['M4','M7','M8']);ax.set_title(title,loc='left');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
 if col=='final_coverage':ax.set_ylim(94.8,96.1);ax.axhline(95,color='black',ls='--',lw=.8,label='95% target')
axs[0].legend(loc='upper left',frameon=False,fontsize=6);fig.tight_layout(w_pad=1)
save(fig,'conformal_summary','Table_B_conformal_reliability.csv; 24 matched conditions, 10 seeds, target 95%')
c=pd.read_csv(ROOT/'data/Table_C_adaptive_acquisition.csv')
y=np.arange(9);fig,axs=plt.subplots(1,3,figsize=(7.05,3.45),sharey=True)
labels=['A0 Full','A1 None','A2 Random','A3 Cheapest','A4 Fixed','A5 Static','A6 Entropy','A7 Unweighted','A8 Proposed']
for ax,col,mult,title in zip(axs,['accuracy','coverage','mean_cost'],[100,100,1],['(a) Accuracy (%)','(b) Terminal coverage (%)','(c) Mean cost (units)']):
 vals=c[col].to_numpy()*mult;lo=c[col.replace('mean_cost','cost')+'_lo'].to_numpy()*mult;hi=c[col.replace('mean_cost','cost')+'_hi'].to_numpy()*mult
 ax.errorbar(vals,y,xerr=np.vstack([vals-lo,hi-vals]),fmt='none',ecolor='#929daa',capsize=2,lw=1)
 ax.scatter(vals,y,c=[colors[2] if p=='A8' else colors[1] if p=='A6' else colors[0] for p in c.policy],s=23,zorder=3)
 ax.set_title(title,loc='left');ax.grid(axis='x',alpha=.18);ax.set_ylim(8.5,-.5)
 if col=='coverage':ax.axvline(95,color='black',ls='--',lw=.7)
axs[0].set_yticks(y,labels);fig.tight_layout(w_pad=1)
save(fig,'policy_intervals','Table_C_adaptive_acquisition.csv; saved pointwise 95% conditional record-cluster bootstrap intervals')
fig,axs=plt.subplots(1,2,figsize=(7.05,2.7))
axs[0].bar(y,100*c.zero_cost_fraction,color=[colors[2] if p=='A8' else colors[0] for p in c.policy]);axs[0].set_ylabel('Episodes with no purchase (%)');axs[0].set_ylim(0,105)
width=.8
empty=c.empty_rate.to_numpy()*100;single=c.singleton_rate.to_numpy()*100;multi=(1-c.empty_rate-c.singleton_rate-c.full_rate).to_numpy()*100;full=c.full_rate.to_numpy()*100
bottom=np.zeros(9)
for vals,label,color in zip([empty,single,multi,full],['Empty','Singleton','Multi-label','Full set'],['#b95353','#26877e','#7499bf','#c6cbd2']):
 axs[1].bar(y,vals,bottom=bottom,label=label,color=color);bottom+=vals
axs[1].set_ylabel('Terminal predictions (%)');fig.legend(*axs[1].get_legend_handles_labels(),frameon=False,ncol=4,loc='upper center',bbox_to_anchor=(.57,1.05),fontsize=7)
for i,ax in enumerate(axs):ax.set_xticks(y,c.policy);ax.set_ylim(0,105);ax.grid(axis='y',alpha=.13);ax.set_axisbelow(True)
axs[0].set_title('(a) Purchase behavior',loc='left');axs[1].set_title('(b) Prediction-set composition',loc='left')
fig.tight_layout(w_pad=2,rect=(0,0,1,.92));save(fig,'purchase_and_set_profile','Table_C_adaptive_acquisition.csv; multi-label rate derived as 1-empty-singleton-full')
d=pd.read_csv(ROOT/'data/final_ablation_table.csv')
fig,axs=plt.subplots(1,2,figsize=(7.05,2.8));models=[('M8_noise_aware','global'),('M4_GNB_marginal','global'),('M7_full_marginal','global'),('M8_noise_aware','mondrian')]
for j,scenario in enumerate(['clean','noisy']):
 sub=d[d.scenario==scenario];sub=sub.set_index(['model','method']).loc[models]
 for ax,col,mult in zip(axs,['accuracy','mean_cost'],[100,1]):ax.bar(np.arange(4)+(j-.5)*.34,sub[col]*mult,.33,color=colors[j],label=scenario.title())
for ax,title in zip(axs,['(a) Point accuracy (%)','(b) Mean relative cost']):
 ax.set_xticks(np.arange(4),['M8 / G','M4 / G','M7 / G','M8 / M']);ax.set_title(title,loc='left');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
axs[0].set_ylim(75,100);axs[0].legend(frameon=False);fig.tight_layout(w_pad=2)
save(fig,'acquisition_ablation','final_ablation_table.csv; A8, cost B, budget 7; G global and M Mondrian provisional decision sets; all terminal calibration global')
# Explanatory architecture, deliberately not presented as an experimental graph.
fig,ax=plt.subplots(figsize=(7.05,2.75));ax.set_xlim(0,10);ax.set_ylim(0,4);ax.axis('off')
def box(x,y,w,h,text,color='#edf2f7'):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.08,rounding_size=.06',facecolor=color,edgecolor='#48617a',lw=.8));ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=8)
def arrow(a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=10,lw=.9,color='#48617a'))
box(.15,2.3,2.3,1.1,'Public observations\nmask + assumed noise\nremaining budget')
box(3.05,2.3,2.6,1.1,'Gaussian posterior\nM4 / M7 / M8\nNo hidden label or reading')
box(6.3,2.3,3.4,1.1,'Frozen provisional sets\nConditional mixture sampling\nGuarded utility / cost')
arrow((2.55,2.85),(2.95,2.85));arrow((5.75,2.85),(6.2,2.85))
box(6.3,.25,3.4,1.0,'Purchase selected action\nor STOP\nRetain acquisition trace','#edf6f3');arrow((8,2.2),(8,1.4))
box(.15,.25,5.45,1.0,'After STOP: independent terminal calibration\nFinal threshold is never fed back to the policy','#faf0e9');arrow((6.2,.75),(5.7,.75));ax.text(3.8,2.0,'Observed state updates only after purchase',ha='center',fontsize=8,color='#48617a');arrow((6.3,1.8),(1.3,1.8));arrow((1.3,1.8),(1.3,2.2))
fig.tight_layout();save(fig,'system_architecture','Explanatory diagram of the recorded procedure; not measured performance')
(ROOT/'figure_provenance.json').write_text(json.dumps(paths,indent=2))

# Consistent, print-readable rendering of the final robustness table.
a=pd.read_csv(ROOT/'data/Table_A_robust_classification.csv')
fig,ax=plt.subplots(figsize=(7.05,2.8));x=np.arange(len(a));w=.25
for j,(col,label,color) in enumerate(zip(['clean_f1','missing_input_f1','noisy_input_f1'],['Clean','Missing inputs','Noisy inputs'],['#486a92','#26877e','#c26c41'])):
 ax.bar(x+(j-1)*w,a[col],w,color=color,label=label)
ax.set_xticks(x,['EGNB*','Median*','M4 diagonal','M7 full','M8 noise-aware']);ax.set_ylabel('Macro F1');ax.set_ylim(0,1.08);ax.set_yticks(np.arange(0,1.01,.2));ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True);ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.2))
fig.tight_layout();save(fig,'robustness_summary','Table_A_robust_classification.csv; exact saved condition-family averages; EGNB and Median duplicate the fitting-only median-adapted baseline')
(ROOT/'figure_provenance.json').write_text(json.dumps(paths,indent=2))
