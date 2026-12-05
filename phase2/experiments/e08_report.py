"""Final measured tables A-C, paired record-level inference and H1-H3."""
import json
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from phase2.src.foundation import write_json
from phase2.src.acquisition import clean_json
from phase2.src.final_evaluation import pareto_frontier,append_access,digest
from phase2.experiments.e04_robustness import _paired_bootstrap_for_comparison,_holm
from phase2.experiments.e06_analysis import cluster_vectors,intervals,paired_difference,RATE_COLUMNS

RELKEY=['scenario','model','method','target']
ACQKEY=['family','scenario','model','method','cost_schedule','budget','policy','target','terminal_method']
MODELS=['Phase2_EGNB','M2_EGNB_median','M4_GNB_marginal','M7_full_marginal','M8_noise_aware']


def read_compact(paths,columns,categorical):
    frames=[]
    for path in paths:
        frame=pd.read_csv(path,usecols=columns)
        for c in categorical: frame[c]=frame[c].astype('category')
        for c in ['covered','correct','empty','singleton','singleton_correct','full','set_size','observed_count','provisional_size','purchased']:
            if c in frame: frame[c]=frame[c].astype('int8')
        frames.append(frame)
    result=pd.concat(frames,ignore_index=True)
    for c in categorical: result[c]=result[c].astype('category')
    return result


def pvalue(differences):
    d=np.asarray(differences,dtype=float)
    return float(wilcoxon(d).pvalue) if np.any(np.abs(d)>1e-14) else 1.


def missing_scenarios(metrics):
    return (metrics.experiment=='E2_missingness')&~metrics.scenario.isin(['MCAR_m00','MAR_m00','MNAR_m00','S1_all'])


def table_a(metrics):
    rows=[]
    for model in MODELS:
        b=metrics[metrics.model==model]
        clean=b[(b.scenario=='MCAR_m00')&(b.seed==42)].macro_f1.mean()
        missing=b[missing_scenarios(b)].macro_f1.mean()
        noise=b[b.scenario.str.match(r'noise_n(05|10|20|30|50)_matched$')].macro_f1.mean()
        rows.append({'model':model,'clean_f1':float(clean),'missing_input_f1':float(missing),'noisy_input_f1':float(noise),
            'missing_adapter':'fitting-only median imputation' if model in MODELS[:2] else 'exact Gaussian marginalization'})
    return pd.DataFrame(rows)


def binary_pair(a,b,weights):
    index=['seed','row_id']
    aa=a.set_index(index).sort_index();bb=b.set_index(index).sort_index()
    if not aa.index.equals(bb.index): raise ValueError('Paired rows are not aligned')
    va=aa.reset_index().groupby('row_id')[['correct','cost']].mean()
    vb=bb.reset_index().groupby('row_id')[['correct','cost']].mean()
    diff=va-vb;draws=weights@diff.to_numpy()/len(diff)
    result={}
    for j,name in enumerate(['accuracy','cost']):
        lo,hi=np.quantile(draws[:,j],[.025,.975])
        result.update({name+'_difference':float(diff.iloc[:,j].mean()),name+'_lo':float(lo),name+'_hi':float(hi),
                       name+'_p':pvalue(diff.iloc[:,j])})
    return result


def macro_pair(a,b,classes,cfg):
    aa=a.sort_values(['seed','row_id']);bb=b.sort_values(['seed','row_id'])
    if not np.array_equal(aa[['seed','row_id']],bb[['seed','row_id']]): raise ValueError('Macro F1 pairing failed')
    seeds=sorted(aa.seed.unique())
    y=pd.Categorical(aa[aa.seed==seeds[0]].true_label,categories=classes).codes
    pa=[pd.Categorical(aa[aa.seed==seed].point_prediction,categories=classes).codes for seed in seeds]
    pb=[pd.Categorical(bb[bb.seed==seed].point_prediction,categories=classes).codes for seed in seeds]
    point,lo,hi,_,_,p=_paired_bootstrap_for_comparison(pa,pb,y,len(classes),
            np.random.default_rng(cfg['bootstrap_seed']),cfg['bootstrap_replicates'])
    return {'macro_f1_difference':point,'macro_f1_lo':lo,'macro_f1_hi':hi,'macro_f1_cluster_p':p}


def classification(out,cfg,classes):
    folder=out/'classification_reliability'
    metrics=pd.concat([pd.read_csv(folder/f'classification_metrics_seed{s}.csv') for s in cfg['classification_seeds']],ignore_index=True)
    metrics.to_csv(out/'classification_metrics.csv',index=False)
    a=table_a(metrics);a.to_csv(out/'Table_A_robust_classification.csv',index=False)
    columns=['row_id','seed','scenario','experiment','model','true_label','point_prediction','correct']
    data=read_compact([folder/f'classification_rows_seed{s}.csv.gz' for s in cfg['classification_seeds']],columns,
                      ['scenario','experiment','model','true_label','point_prediction'])
    comparisons=[]
    scenarios=metrics[['experiment','scenario']].drop_duplicates()
    for row in scenarios.itertuples():
        pairs=[('M7_full_marginal','M4_GNB_marginal')] if row.experiment=='E2_missingness' else [
            ('M7_full_marginal','M4_GNB_marginal'),('M8_noise_aware','M7_full_marginal')]
        block=data[data.scenario==row.scenario]
        for ma,mb in pairs:
            result=macro_pair(block[block.model==ma],block[block.model==mb],classes,cfg)
            comparisons.append({'experiment':row.experiment,'scenario':row.scenario,'model_a':ma,'model_b':mb,**result})
    comparisons=pd.DataFrame(comparisons)
    comparisons['holm_adjusted_p']=_holm(comparisons.macro_f1_cluster_p.to_numpy())
    comparisons.to_csv(out/'H1_paired_classification.csv',index=False)
    return metrics,a,comparisons


def reliability(out,cfg,weights):
    folder=out/'classification_reliability'
    metrics=[]
    for seed in cfg['reliability_seeds']:
        for record in json.loads((folder/f'reliability_metrics_seed{seed}.json').read_text()): metrics.append(record)
    flat=pd.DataFrame([{k:v for k,v in r.items() if k not in ['per_class','observation_groups','ece_bins']} for r in metrics])
    flat.to_csv(out/'final_reliability_metrics.csv',index=False)
    table=flat[(flat.target==.95)&flat.matched].groupby(['model','method'],as_index=False).agg(
        final_coverage=('coverage','mean'),mean_set_size=('mean_set_size','mean'),empty_rate=('empty_rate','mean'),
        covered_count=('covered_count','sum'),record_seed_condition_denominator=('count','sum'))
    table['target']=.95;table['unique_test_records']=440
    table.to_csv(out/'Table_B_conformal_reliability.csv',index=False)
    columns=RELKEY+['seed','row_id','true_label','point_prediction','correct','covered','set_size','empty','singleton','singleton_correct','full','observed_count']
    data=read_compact([folder/f'reliability_rows_seed{s}.csv.gz' for s in cfg['reliability_seeds']],columns,
                      ['scenario','model','method','true_label','point_prediction'])
    data['abstain']=(data.set_size!=1).astype('int8')
    summaries=[];paired=[]
    grouped={key:d for key,d in data.groupby(RELKEY,observed=True,sort=True)}
    for key,d in grouped.items():
        result=intervals(cluster_vectors(d),weights)
        summaries.append({**dict(zip(RELKEY,key)),**result,'covered_count':int(d.covered.sum()),'count':len(d),
            'unique_records':d.row_id.nunique(),'coverage_gap':result['coverage']-key[-1]})
    summary=pd.DataFrame(summaries);summary.to_csv(out/'final_reliability_intervals.csv',index=False)
    for key,d in grouped.items():
        scenario,model,method,target=key
        if target not in [.9,.95]: continue
        refs=[]
        if method=='mondrian': refs.append(('mondrian_minus_global',(scenario,model,'global',target)))
        if model!='M4_GNB_marginal': refs.append(('model_minus_M4',(scenario,'M4_GNB_marginal',method,target)))
        ca,ev=scenario.split('__')
        if ca!=ev: refs.append(('mismatched_minus_matched',(ev+'__'+ev,model,method,target)))
        for label,ref in refs:
            result=paired_difference(d,grouped[ref],weights)
            paired.append({**dict(zip(RELKEY,key)),'comparison':label,
                'reference_scenario':ref[0],'reference_model':ref[1],'reference_method':ref[2],
                **{k+'_difference':v for k,v in result.items()}})
    comparisons=pd.DataFrame(paired);comparisons.to_csv(out/'H2_paired_reliability.csv',index=False)
    groups=[];crops=[]
    for r in metrics:
        common={k:r[k] for k in ['seed','scenario','model','method','target','matched']}
        for g,v in r['observation_groups'].items(): groups.append({**common,'group':g,**v})
        for c,v in r['per_class'].items(): crops.append({**common,'crop':c,**v})
    group=pd.DataFrame(groups);group.to_csv(out/'reliability_group_coverage.csv',index=False)
    crop=pd.DataFrame(crops);crop.to_csv(out/'reliability_crop_coverage.csv',index=False)
    return flat,table,summary,comparisons,group,crop


def acquisition(out,cfg,classes,weights):
    folder=out/'acquisition'
    paths=[folder/f'{seed}_{scenario}_rows.csv.gz' for seed in cfg['acquisition_seeds'] for scenario in cfg['acquisition_conditions']]
    columns=ACQKEY+['row_id','seed','true_label','point_prediction','correct','covered','set_size','empty','singleton',
        'singleton_correct','full','cost','purchased','stop_reason','runtime_seconds','initial_set_size','provisional_size','provisional_covered']
    data=read_compact(paths,columns,['family','scenario','model','method','cost_schedule','policy','terminal_method','true_label','point_prediction','stop_reason'])
    data['abstain']=(data.set_size!=1).astype('int8')
    groups={key:d for key,d in data.groupby(ACQKEY,observed=True,sort=True)}
    summary=[]
    for key,d in groups.items():
        stats=intervals(cluster_vectors(d),weights)
        by_row=d.groupby('row_id')[['correct','cost']].mean();draw=weights@by_row.to_numpy()/len(by_row)
        al,ah=np.quantile(draw[:,0],[.025,.975]);cl,ch=np.quantile(draw[:,1],[.025,.975])
        summary.append({**dict(zip(ACQKEY,key)),**stats,'accuracy':float(d.correct.mean()),'accuracy_lo':al,'accuracy_hi':ah,
            'mean_cost':float(d.cost.mean()),'cost_lo':cl,'cost_hi':ch,'mean_purchased':float(d.purchased.mean()),
            'covered_count':int(d.covered.sum()),'count':len(d),'unique_test_records':d.row_id.nunique(),
            'zero_cost_fraction':float((d.cost==0).mean()),'initial_empty_fraction':float((d.initial_set_size==0).mean()),
            'initial_singleton_fraction':float((d.initial_set_size==1).mean()),
            'runtime_per_episode':float(d.runtime_seconds.mean()),'privileged_reference':key[6]=='A9'})
    summary=pd.DataFrame(summary);summary.to_csv(out/'final_acquisition_intervals.csv',index=False)
    mask=(summary.family=='E6')&(summary.scenario=='noisy')&(summary.cost_schedule=='B')&(summary.budget==11)&(
        summary.target==.95)&(summary.terminal_method=='global')&(summary.policy!='A9')
    table=summary[mask].copy();table.to_csv(out/'Table_C_adaptive_acquisition.csv',index=False)
    paired=[]
    for key,d in groups.items():
        family,scenario,model,method,cost,budget,policy,target,terminal=key
        if family!='E6' or policy!='A8' or terminal!='global': continue
        for comparator in ['A0','A1','A2','A4','A5','A6','A7']:
            ref=(family,scenario,model,method,cost,budget,comparator,target,terminal)
            result=paired_difference(d,groups[ref],weights)
            binary=binary_pair(d,groups[ref],weights);macro=macro_pair(d,groups[ref],classes,cfg)
            paired.append({**dict(zip(ACQKEY,key)),'comparator':comparator,**{k+'_difference':v for k,v in result.items()},**binary,**macro})
    comparisons=pd.DataFrame(paired)
    for endpoint in ['accuracy','cost']:
        comparisons[endpoint+'_holm_adjusted_p']=_holm(comparisons[endpoint+'_p'].to_numpy())
    comparisons['macro_f1_holm_adjusted_p']=_holm(comparisons.macro_f1_cluster_p.to_numpy())
    comparisons.to_csv(out/'H3_paired_acquisition.csv',index=False)
    frontier=[]
    main=summary[(summary.family=='E6')&(summary.policy!='A9')&(summary.target==.95)&(summary.terminal_method=='global')]
    for (scenario,cost),block in main.groupby(['scenario','cost_schedule']):
        for metric in ['accuracy','coverage']:
            front=pareto_frontier(block,metric);front['frontier_metric']=metric;frontier.append(front)
    pd.concat(frontier).to_csv(out/'accuracy_coverage_cost_frontiers.csv',index=False)
    stop=data[(data.target==.95)&(data.terminal_method=='global')].groupby(
        ['family','scenario','model','method','cost_schedule','budget','policy','stop_reason'],observed=True).size().reset_index(name='record_seed_count')
    stop.to_csv(out/'final_stop_reasons.csv',index=False)
    ablation=summary[(summary.budget==7)&(summary.cost_schedule=='B')&(summary.policy=='A8')&(
        summary.target==.95)&(summary.terminal_method=='global')&summary.family.isin(['E6','E7'])]
    ablation.to_csv(out/'final_ablation_table.csv',index=False)
    # Macro F1 belongs to actual class-wise counts, not averaging class labels.
    metric=[]
    for seed in cfg['acquisition_seeds']:
        for scenario in cfg['acquisition_conditions']:
            for r in json.loads((folder/f'{seed}_{scenario}_metrics.json').read_text()):
                metric.append({k:v for k,v in r.items() if k not in ['per_class','observation_groups','ece_bins']})
    pd.DataFrame(metric).to_csv(out/'final_acquisition_metrics.csv',index=False)
    return summary,table,comparisons,ablation,stop


def hypothesis_results(a,h1,rs,h2,ac,h3):
    matched=rs[rs.scenario.map(lambda s:s.split('__')[0]==s.split('__')[1])&(rs.target==.95)]
    contrast=h3[(h3.scenario=='noisy')&(h3.budget==11)&(h3.target==.95)]
    entropy=contrast[contrast.comparator=='A6'];initial=contrast[contrast.comparator=='A1']
    return {
        'H1':{'assessment':'mixed','Table_A':a.to_dict('records'),
            'full_covariance_positive_conditions':int((h1[h1.model_a=='M7_full_marginal'].macro_f1_difference>0).sum()),
            'full_covariance_negative_conditions':int((h1[h1.model_a=='M7_full_marginal'].macro_f1_difference<0).sum()),
            'evidence':'Condition-specific F1 intervals and Holm-adjusted comparisons in H1_paired_classification.csv; no universal covariance claim.'},
        'H2':{'assessment':'mixed','matched_95_coverage_min':float(matched.coverage.min()),
            'matched_95_coverage_max':float(matched.coverage.max()),
            'conditional_intervals_entirely_below_target':int((matched.coverage_hi<.95).sum()),
            'mismatch_mean_coverage_effect':float(h2[(h2.comparison=='mismatched_minus_matched')&(h2.target==.95)].coverage_difference.mean()),
            'evidence':'Per-condition final coverage and efficiency, group counts and mismatch contrasts retained. Conditional bootstrap does not include calibration variability.'},
        'H3':{'assessment':'mixed','primary_noisy_full_budget_vs_entropy':entropy.to_dict('records'),
            'primary_noisy_full_budget_vs_no_acquisition':initial.to_dict('records'),
            'evidence':'A8 must demonstrate benefits beyond initial weather information. Point accuracy, independent final coverage, cost and uncertainty are reported jointly; no zero-cost-baseline superiority assumed.'}}


def markdown_tables(out,a,b,c,hyp):
    lines=['# Final experimental evidence: Tables A–C','',
        'All values are computed from the frozen evaluation on 440 locked-test records after independent calibration on 528 records. '
        'The same original rows are reused over synthetic conditions and seeds. Phase 1 previously inspected this test split; '
        'these are final Phase 2 benchmark results, not a fresh field validation.','',
        '## Table A — Robust classification','',
        'Clean is the uncorrupted test set. Missing-input F1 equally averages 21 positive MCAR/MAR/MNAR settings and seven structured masks, '
        'including no observations. Noisy-input F1 averages five positive matched Gaussian-noise levels. Ten corruption seeds; macro F1.','',
        '| Model | Clean F1 | Missing-input F1 | Noisy-input F1 |','| --- | ---: | ---: | ---: |']
    for r in a.itertuples(): lines.append(f'| {r.model} | {r.clean_f1:.4f} | {r.missing_input_f1:.4f} | {r.noisy_input_f1:.4f} |')
    lines+=['','Phase 2 EGNB uses a fitting-only median adapter under missing inputs. Its saved pipeline is identical to M2; '
        'the duplicated row is a transparent reference, not an independent method.','',
        '## Table B — Conformal reliability','',
        '95% nominal coverage, unscaled probabilities, equal-weight mean over 24 matched conditions and ten seeds. '
        'Each threshold uses one score per original calibration record, without pooling seeds.','',
        '| Method | Target | Final coverage | Mean set size | Empty rate |','| --- | ---: | ---: | ---: | ---: |']
    for r in b.itertuples(): lines.append(f'| {r.model} + {r.method} | 95% | {r.final_coverage:.4f} | {r.mean_set_size:.4f} | {r.empty_rate:.4f} |')
    lines+=['','## Table C — Adaptive measurement acquisition','',
        'Noisy measurements (0.1 fitting SD), relative-cost schedule B, identical full budget 11 for all policies, '
        'three seeds and 440 original test records. M8/global provisional 90% objectives; independent final global 95% terminal sets. '
        'The full budget ensures A0 genuinely buys every soil measurement. Oracle is reported separately.','',
        '| Policy | Accuracy | Final coverage | Mean set size | Mean cost |','| --- | ---: | ---: | ---: | ---: |']
    names={'A0':'Full acquisition','A1':'No acquisition','A2':'Random','A3':'Cheapest first','A4':'Fixed order',
           'A5':'Static subset','A6':'Entropy','A7':'Unweighted conformal','A8':'Proposed A8'}
    for r in c.sort_values('policy').itertuples(): lines.append(f'| {names[r.policy]} | {r.accuracy:.4f} | {r.coverage:.4f} | {r.mean_set_size:.4f} | {r.mean_cost:.4f} |')
    lines+=['','## Interpretation and safeguards','',
        '- Decisions, source/model/split hashes, costs, budgets, seeds and analysis were frozen before reserved access. '
        'Every acquisition procedure was calibrated on its own terminal outputs. Final thresholds never influenced acquisition.',
        '- Accuracy–cost and coverage–cost frontiers, ablations and paired differences are saved alongside these tables. '
        'Bootstrap intervals keep all corruption seeds of each original test row together and are conditional on fitted thresholds. '
        'They do not include calibration-sample variability or justify simultaneous coverage guarantees across all conditions.',
        '- The no-acquisition baseline is central: low A8 cost may reflect already-informative weather features or stopping, not useful acquisition. '
        'A8 versus A1, A6 and A5 comparisons include accuracy, macro F1, coverage, set size and cost; empty sets remain failures/abstentions.',
        '- Intermediate cardinality loss cannot improve below one, so singleton no-positive-utility stops can occur before confidence is met. '
        'Independent terminal calibration may enlarge sets after those decisions; no retrospective policy adjustment was made.',
        '- All costs are synthetic relative units. Matching synthetic corruptions does not prove field reliability. Fixed stratified class quotas, '
        'historical test inspection, Gaussian/noise misspecification and distribution shifts qualify theoretical conformal claims. '
        'There is no guarantee for each individual farm or arbitrary shift.',
        '- A9 uses privileged labels/realized future readings and is an optimistic nondeployable reference. '
        'No ordinary conformal validity claim is attached to it.','',
        '## H1–H3 assessments','']
    for name,item in hyp.items(): lines.append(f'- {name}: **{item["assessment"]}**. {item["evidence"]}')
    (out/'MANUSCRIPT_TABLES_AND_FINDINGS.md').write_text('\n'.join(lines),encoding='utf-8')


def figures(out,a,b,rel,h2,group,crop,ac,h3,abl,stops):
    folder=out/'figures';folder.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name):
        fig.tight_layout();fig.savefig(folder/(name+'.png'),dpi=300);fig.savefig(folder/(name+'.pdf'));plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5));a.set_index('model')[['clean_f1','missing_input_f1','noisy_input_f1']].plot.bar(ax=ax)
    ax.set_ylabel('Final test macro F1');ax.tick_params(axis='x',labelsize=8);save(fig,'01_robust_classification')
    rel=rel.copy();rel['label']=rel.model.str[:2]+' '+rel.method
    matched=rel[rel.scenario.map(lambda s:s.split('__')[0]==s.split('__')[1])]
    fig,ax=plt.subplots(figsize=(8,5))
    for label,d in matched.groupby('label'):
        v=d.groupby('target').coverage.mean();ax.plot(v.index,v.values,'o-',label=label)
    ax.plot([.8,1],[.8,1],'k--');ax.set(xlabel='Nominal coverage',ylabel='Final matched-condition coverage');ax.legend(fontsize=8)
    save(fig,'02_nominal_final_coverage')
    fig,ax=plt.subplots(figsize=(8,5))
    for label,d in rel[rel.target==.95].groupby('label'): ax.scatter(d.mean_set_size,d.coverage,label=label,s=16)
    ax.axhline(.95,color='black',ls='--');ax.set(xlabel='Mean final set size',ylabel='Final coverage');ax.legend(fontsize=8)
    save(fig,'03_final_coverage_efficiency')
    for prefix,name in [('MCAR','04_missingness_coverage'),('noise','05_noise_coverage')]:
        fig,ax=plt.subplots(figsize=(8,5))
        for label,d in matched[(matched.target==.95)&matched.scenario.str.startswith(prefix)].groupby('label'):
            d=d.copy();d['level']=d.scenario.str.split('__').str[0].str.extract(r'(\d+)').astype(float)/100
            d=d.sort_values('level');ax.plot(d.level,d.coverage,'o-',label=label)
        ax.set(xlabel=prefix+' level',ylabel='Final coverage at nominal 95%');ax.legend(fontsize=8);save(fig,name)
    for frame,column,name in [(group,'group','06_group_coverage'),(crop,'crop','07_crop_coverage')]:
        d=frame[(frame.target==.95)&frame.matched].copy();d['label']=d.model.str[:2]+' '+d.method
        table=d.pivot_table(index='label',columns=column,values='coverage',aggfunc='mean')
        fig,ax=plt.subplots(figsize=(11,4));im=ax.imshow(table,vmin=0,vmax=1,cmap='viridis',aspect='auto')
        ax.set_xticks(range(len(table.columns)),table.columns,rotation=90);ax.set_yticks(range(len(table)),table.index)
        fig.colorbar(im,ax=ax);save(fig,name)
    fig,ax=plt.subplots(figsize=(10,5));d=h2[(h2.comparison=='mismatched_minus_matched')&(h2.target==.95)]
    d.groupby('scenario').coverage_difference.mean().plot.barh(ax=ax);ax.set_xlabel('Mismatched minus matched final coverage')
    save(fig,'08_calibration_mismatch')
    main=ac[(ac.family=='E6')&(ac.scenario=='noisy')&(ac.cost_schedule=='B')&(ac.target==.95)&(
        ac.terminal_method=='global')&(ac.policy!='A9')]
    for metric,title,name in [('accuracy','Point accuracy','09_accuracy_cost'),('coverage','Final coverage','10_coverage_cost'),
                               ('mean_set_size','Mean final set size','11_set_size_cost')]:
        fig,ax=plt.subplots(figsize=(9,5))
        for policy,d in main.groupby('policy'):
            d=d.sort_values('budget');ax.plot(d.mean_cost,d[metric],'o-',label=policy)
        ax.set(xlabel='Mean synthetic relative cost',ylabel=title);ax.legend(ncol=3,fontsize=8);save(fig,name)
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    d=h3[(h3.comparator=='A1')&(h3.scenario=='noisy')&(h3.target==.95)].sort_values('budget')
    for ax,point,lo,hi,label in zip(axes,['accuracy_difference','coverage_difference','cost_difference'],
            ['accuracy_lo','coverage_lo_difference','cost_lo'],['accuracy_hi','coverage_hi_difference','cost_hi'],
            ['A8 − A1 accuracy','A8 − A1 coverage','A8 − A1 cost']):
        ax.errorbar(d.budget,d[point],yerr=[np.maximum(0,d[point]-d[lo]),np.maximum(0,d[hi]-d[point])],fmt='o-');ax.axhline(0,color='black',ls='--')
        ax.set(xlabel='Budget',ylabel=label)
    save(fig,'12_proposed_vs_no_acquisition')
    fig,axes=plt.subplots(1,3,figsize=(13,4));d=abl[abl.scenario=='noisy'].copy();d['label']=d.model.str[:2]+' '+d.method
    for ax,metric in zip(axes,['accuracy','coverage','mean_cost']): d.set_index('label')[metric].plot.bar(ax=ax,title=metric)
    save(fig,'13_component_ablations')
    fig,ax=plt.subplots(figsize=(10,5));stops[(stops.scenario=='noisy')&(stops.budget==11)&(stops.family=='E6')].pivot_table(
        index='policy',columns='stop_reason',values='record_seed_count',aggfunc='sum',fill_value=0).plot.bar(stacked=True,ax=ax)
    ax.set_ylabel('Repeated record/seed count');ax.legend(fontsize=7);save(fig,'14_final_stopping_behavior')
    fig,ax=plt.subplots(figsize=(9,5));main.set_index('policy')[['empty_rate','singleton_rate','full_rate']].groupby('policy').mean().plot.bar(ax=ax)
    ax.set_ylabel('Mean final set fraction across budgets');save(fig,'15_final_set_types')


def report(out,cfg):
    start=time.perf_counter();root=out.parents[1]
    classes=json.loads((root/'results/gaussian/model_config.json').read_text())['class_order']
    for seed in cfg['classification_seeds']:
        if not (out/'classification_reliability'/f'seed{seed}_complete.json').exists(): raise ValueError('Classification/reliability runs incomplete')
    for seed in cfg['acquisition_seeds']:
        for scenario in cfg['acquisition_conditions']:
            if not (out/'acquisition'/f'{seed}_{scenario}_complete.json').exists(): raise ValueError('Acquisition runs incomplete')
    append_access(out/'access_log.jsonl','final_analysis_start')
    weights=np.random.default_rng(cfg['bootstrap_seed']).multinomial(440,np.ones(440)/440,size=cfg['bootstrap_replicates'])
    cm,a,h1=classification(out,cfg,classes)
    flat,b,rel,h2,group,crop=reliability(out,cfg,weights)
    ac,c,h3,abl,stops=acquisition(out,cfg,classes,weights)
    hypotheses=hypothesis_results(a,h1,rel,h2,ac,h3)
    write_json(out/'hypothesis_assessment.json',clean_json(hypotheses))
    markdown_tables(out,a,b,c,hypotheses)
    figures(out,a,b,rel,h2,group,crop,ac,h3,abl,stops)
    timings=[json.loads(p.read_text()) for p in (out/'acquisition').glob('*_complete.json')]
    classification_times=[json.loads(p.read_text()) for p in (out/'classification_reliability').glob('*_complete.json')]
    record={'status':'complete','stage':'Prompt08','classification_seeds':cfg['classification_seeds'],
        'acquisition_seeds':cfg['acquisition_seeds'],'unique_test_records':440,'final_calibration_records':528,
        'classification_metric_rows':len(cm),'reliability_metric_rows':len(flat),'acquisition_summary_rows':len(ac),
        'calibration_episodes':sum(x['calibration_episodes'] for x in timings),
        'test_acquisition_episodes':sum(x['test_episodes'] for x in timings),
        'acquisition_seconds':sum(x['seconds'] for x in timings),'classification_reliability_seconds':sum(x['seconds'] for x in classification_times),
        'report_seconds':time.perf_counter()-start,'figures':15,'tables':['A','B','C'],
        'hypothesis_assessments':{k:v['assessment'] for k,v in hypotheses.items()},'freeze_manifest':'freeze_manifest.json',
        'limitations':'Prior Phase1 test inspection, fixed stratification, repeated conditions, synthetic noise/costs, conditional bootstrap; no per-farm/field/arbitrary-shift guarantee.'}
    write_json(out/'completion.json',record);append_access(out/'access_log.jsonl','final_analysis_complete')
    print(json.dumps(record,indent=2),flush=True)
