"""Measured E5 tables, conditional cluster intervals and figures."""
import json
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phase2.src.foundation import write_json
from phase2.experiments.e06_reliability import KEY


RATE_COLUMNS=['covered','set_size','empty','singleton','singleton_correct','full','abstain']


def cluster_vectors(frame):
    if frame.duplicated(['seed','row_id']).any(): raise ValueError('Duplicate paired rows')
    counts=frame.groupby('row_id').size()
    if counts.nunique()!=1: raise ValueError('Unbalanced seed clusters')
    return frame.groupby('row_id',sort=True)[RATE_COLUMNS].mean()


def intervals(vectors, weights):
    # Same bootstrap row draws used across methods; all seeds of a row stay together.
    values=vectors.to_numpy()
    means=values.mean(0)
    draws=weights@values/values.shape[0]
    mapping={'coverage':0,'mean_set_size':1,'empty_rate':2,'singleton_rate':3,'full_rate':5,'abstention_rate':6}
    result={}
    for name,i in mapping.items():
        low,high=np.quantile(draws[:,i],[.025,.975])
        result.update({name:float(means[i]),name+'_lo':float(low),name+'_hi':float(high)})
    valid=draws[:,3]>0
    accuracy=means[4]/means[3] if means[3]>0 else None
    bounds=np.quantile(draws[valid,4]/draws[valid,3],[.025,.975]) if valid.any() else [None,None]
    result.update(singleton_accuracy=accuracy,singleton_accuracy_lo=bounds[0],singleton_accuracy_hi=bounds[1],
                  undefined_singleton_bootstrap_replicates=int((~valid).sum()))
    return result


def conditional_group_intervals(data, group, row_ids, weights):
    selected=data['group']==group
    partial=data[['row_id','covered','set_size']].copy()
    partial['denominator']=selected.astype(int)
    partial['covered']=partial.covered*selected
    partial['set_size']=partial.set_size*selected
    cluster=partial.groupby('row_id')[['denominator','covered','set_size']].sum().reindex(row_ids,fill_value=0)
    draws=weights@cluster.to_numpy()
    valid=draws[:,0]>0
    result={'undefined_group_bootstrap_replicates':int((~valid).sum())}
    for i,name in [(1,'coverage'),(2,'mean_set_size')]:
        bounds=np.quantile(draws[valid,i]/draws[valid,0],[.025,.975]) if valid.any() else [None,None]
        result[name+'_lo']=bounds[0];result[name+'_hi']=bounds[1]
    return result


def set_type_distribution(frame):
    types=np.select([frame.set_size==0,frame.set_size==1,frame.set_size==22],
                    ['empty','singleton','full'],default='multi_label')
    labels=frame.model.astype(str).str[:2]+' '+frame.method.astype(str)
    return pd.crosstab(labels,types,normalize='index')


def paired_difference(a,b,weights):
    # Alignment includes both original record and corruption seed.
    index=['seed','row_id']
    aa=a.set_index(index).sort_index();bb=b.set_index(index).sort_index()
    if not aa.index.equals(bb.index): raise ValueError('Unpaired method records')
    va=cluster_vectors(aa.reset_index());vb=cluster_vectors(bb.reset_index())
    delta=va-vb
    result=intervals(delta,weights)
    # Singleton accuracy is a ratio per method, not a ratio of count differences.
    da=weights@va.to_numpy()/len(va);db=weights@vb.to_numpy()/len(vb)
    valid=(da[:,3]>0)&(db[:,3]>0)
    point=(va.singleton_correct.mean()/va.singleton.mean()-vb.singleton_correct.mean()/vb.singleton.mean()
           if va.singleton.mean()>0 and vb.singleton.mean()>0 else None)
    bounds=np.quantile(da[valid,4]/da[valid,3]-db[valid,4]/db[valid,3],[.025,.975]) if valid.any() else [None,None]
    result.update(singleton_accuracy=point,singleton_accuracy_lo=bounds[0],singleton_accuracy_hi=bounds[1],
                  undefined_singleton_bootstrap_replicates=int((~valid).sum()))
    return result


def collect(out,cfg):
    outcomes=[]
    cols=KEY+['seed','row_id']+RATE_COLUMNS+['true_label','top_label','group','fallback']
    categories={c:'category' for c in KEY if c!='target'}
    categories.update({c:'category' for c in ['true_label','top_label','group','fallback']})
    categories.update({c:'int8' for c in RATE_COLUMNS})
    categories.update(seed='int16',row_id='int16',target='float64')
    for seed in cfg['seeds']:
        if not (out/f'profile_seed{seed}.json').exists(): raise ValueError(f'Seed {seed} incomplete')
        outcomes.append(pd.read_csv(out/f'outcomes_seed{seed}.csv.gz',usecols=cols,dtype=categories))
    frame=pd.concat(outcomes,ignore_index=True)
    for column in [c for c in cols if c in categories and categories[c]=='category']:
        frame[column]=frame[column].astype('category')
    for name in ['metrics','groups','classes','probability_bins']:
        result=pd.concat([pd.read_csv(out/f'{name}_seed{s}.csv') for s in cfg['seeds']],ignore_index=True)
        result.to_csv(out/f'{name}_all.csv.gz',index=False,compression='gzip')
    return frame


def analyze(out,cfg,classes):
    start=time.perf_counter()
    frame=collect(out,cfg)
    metrics=pd.read_csv(out/'metrics_all.csv.gz')
    if metrics.groupby(['scenario','seed']).evaluation_hash.nunique().max()!=1:
        raise AssertionError('Methods did not share evaluation inputs')
    counts=frame.groupby(KEY+['seed'],observed=True).size()
    if not (counts==121).all(): raise AssertionError('Evaluation denominator changed')
    row_ids=sorted(frame.row_id.unique())
    weights=np.random.default_rng(cfg['bootstrap_seed']).multinomial(len(row_ids),np.ones(len(row_ids))/len(row_ids),
                                                                  size=cfg['bootstrap_replicates'])
    grouped={key:data for key,data in frame.groupby(KEY,observed=True,sort=True)}
    summaries=[]; group_intervals=[]
    for key,data in grouped.items():
        result=intervals(cluster_vectors(data),weights)
        summaries.append({**dict(zip(KEY,key)),**result,'covered_count':int(data.covered.sum()),
            'empty_count':int(data['empty'].sum()),'singleton_count':int(data.singleton.sum()),
            'singleton_correct_count':int(data.singleton_correct.sum()),'full_count':int(data.full.sum()),
            'abstention_count':int(data.abstain.sum()),
            'record_seed_denominator':len(data),'unique_original_records':len(row_ids),
            'repeated_seeds':data.seed.nunique(),'fallback_record_rate':float((data.fallback!='none').mean()),
            'median_set_size':float(data.set_size.median()),
            'coverage_gap':result['coverage']-key[-1],
            'interval_scope':cfg['interval_scope']})
        for group in ['G1','G2','G3']:
            group_intervals.append({**dict(zip(KEY,key)),'group':group,
                **conditional_group_intervals(data,group,row_ids,weights)})
    summary=pd.DataFrame(summaries)
    summary.to_csv(out/'coverage_efficiency_summary.csv',index=False)
    primary=summary[(summary.target==.95)&(summary.scaling=='unscaled')]
    primary.to_csv(out/'comparison_95_all_conditions.csv',index=False)
    matched_rows=summary[summary.scenario.map(lambda x:x.split('__')[0]==x.split('__')[1])]
    matched_overview=matched_rows.groupby(['model','method','scaling','target'],as_index=False).agg(
        covered_count=('covered_count','sum'),record_seed_denominator=('record_seed_denominator','sum'),
        coverage=('coverage','mean'),mean_set_size=('mean_set_size','mean'),empty_rate=('empty_rate','mean'))
    matched_overview['interpretation']='Equal-weight average over declared matched synthetic conditions; 121 original evaluation records reused'
    matched_overview.to_csv(out/'matched_coverage_efficiency_overview.csv',index=False)
    comparisons=[]
    def compare(key_a,key_b,label):
        a,b=grouped[key_a],grouped[key_b]
        result=paired_difference(a,b,weights)
        ca,cb=float(a.covered.mean()),float(b.covered.mean())
        comparable=abs(ca-cb)<=cfg['comparable_coverage_tolerance'] and min(ca,cb)>=key_a[-1]+cfg['minimum_useful_coverage_gap']
        comparisons.append({'comparison':label,**dict(zip(KEY,key_a)),
            'reference_scenario':key_b[0],'reference_model':key_b[1],
            'reference_scaling':key_b[2],'reference_method':key_b[3],
            **{k+'_difference':v for k,v in result.items()},'coverage_a':ca,'coverage_b':cb,
            'comparable_useful_coverage':comparable,'interval_scope':cfg['interval_scope']})
    for key in grouped:
        scenario,model,scaling,method,target=key
        if method=='mondrian': compare(key,(scenario,model,scaling,'global',target),'mondrian_minus_global')
        if scaling=='temperature': compare(key,(scenario,model,'unscaled',method,target),'temperature_minus_unscaled')
        if model!='M4_GNB_marginal': compare(key,(scenario,'M4_GNB_marginal',scaling,method,target),'model_minus_M4')
        a,b=scenario.split('__')
        if a!=b: compare(key,(b+'__'+b,model,scaling,method,target),'mismatched_minus_matched')
    comparisons=pd.DataFrame(comparisons)
    comparisons.to_csv(out/'paired_comparisons.csv',index=False)
    # Group supports distinguish fallback from ordinary thresholds.
    groups=pd.read_csv(out/'groups_all.csv.gz')
    groups['covered_weighted']=groups.covered_count
    groups['set_size_sum']=groups.mean_set_size.fillna(0)*groups['count']
    for field in ['singleton','empty','full']:
        groups[field+'_count']=groups[field+'_rate'].fillna(0)*groups['count']
    group_summary=groups.groupby(KEY+['group'],as_index=False).agg(
        covered_count=('covered_count','sum'),count=('count','sum'),
        calibration_support_min=('calibration_group_support','min'),
        calibration_support_max=('calibration_group_support','max'),
        fallback_seed_count=('fallback',lambda v:int((v!='none').sum())),
        singleton_count=('singleton_count','sum'),empty_count=('empty_count','sum'),full_count=('full_count','sum'),
        set_size_sum=('set_size_sum','sum'))
    group_summary['coverage']=group_summary.covered_count/group_summary['count'].replace(0,np.nan)
    group_summary['mean_set_size']=group_summary.set_size_sum/group_summary['count'].replace(0,np.nan)
    for field in ['singleton','empty','full']:
        group_summary[field+'_rate']=group_summary[field+'_count']/group_summary['count'].replace(0,np.nan)
    group_summary=group_summary.merge(pd.DataFrame(group_intervals),on=KEY+['group'],validate='one_to_one')
    group_summary.to_csv(out/'group_summary.csv',index=False)
    eligible=group_summary[(group_summary['count']>0)&(group_summary.calibration_support_min>=20)].copy()
    ranges=eligible.groupby(KEY).coverage.agg(['min','max','count']).reset_index()
    ranges['coverage_range']=ranges['max']-ranges['min']
    ranges=ranges[ranges['count']>=2]
    ranges.to_csv(out/'supported_group_coverage_ranges.csv',index=False)
    disparity=ranges.pivot(index=['scenario','model','scaling','target'],columns='method',values='coverage_range')
    if {'global','mondrian'}.issubset(disparity.columns):
        disparity['mondrian_minus_global_range']=disparity['mondrian']-disparity['global']
    disparity.to_csv(out/'group_consistency_comparisons.csv')
    overflow=groups[(groups.target==.99)&(groups.fallback=='rank_exceeds_support')]
    overflow.to_csv(out/'finite_support_full_set_fallbacks_99.csv',index=False)
    # Worst classes, persistent crop confusions and all types of failures retained.
    failures=frame[(frame.covered==0)|(frame['empty']==1)|((frame.singleton==1)&(frame.singleton_correct==0))]
    confusing=failures[(failures.true_label!=failures.top_label)&(failures.target==.9)&(failures.scaling=='unscaled')]
    confusion=confusing.groupby(['model','true_label','top_label'],observed=True).size().reset_index(name='repeated_record_count')
    confusion.sort_values('repeated_record_count',ascending=False).to_csv(out/'failure_crop_pairs.csv',index=False)
    class_rows=pd.read_csv(out/'classes_all.csv.gz')
    class_summary=class_rows.groupby(KEY+['class'],as_index=False).agg(covered_count=('covered_count','sum'),count=('count','sum'))
    class_summary['coverage']=class_summary.covered_count/class_summary['count']
    class_summary.sort_values('coverage').to_csv(out/'per_crop_summary.csv',index=False)
    examples=[]
    for seed in cfg['seeds']:
        raw=pd.read_csv(out/f'outcomes_seed{seed}.csv.gz')
        raw=raw[(raw.target==.9)&(raw.scaling=='unscaled')]
        for category,chosen in [('excluded',raw.covered==0),('empty',raw['empty']==1),
                ('wrong_singleton',(raw.singleton==1)&(raw.singleton_correct==0)),
                ('large_set',raw.set_size>=11),('no_observations',raw.evaluation=='none'),
                ('fallback',raw.fallback!='none')]:
            example=raw[chosen].groupby(['model','method','scenario']).head(1).copy()
            example['failure_category']=category
            examples.append(example)
    pd.concat(examples).to_csv(out/'representative_failures.csv.gz',index=False,compression='gzip')
    failure_summary=frame.groupby(KEY,observed=True).agg(
        excluded=('covered',lambda x:int((x==0).sum())),empty=('empty','sum'),
        wrong_singleton=('singleton_correct',lambda x:0),large_set=('set_size',lambda x:int((x>=11).sum())))
    failure_summary['wrong_singleton']=frame.groupby(KEY,observed=True).singleton.sum()-frame.groupby(KEY,observed=True).singleton_correct.sum()
    failure_summary.reset_index().to_csv(out/'failure_summary.csv',index=False)
    assessments=assess(summary,comparisons,group_summary,cfg)
    if 'mondrian_minus_global_range' in disparity:
        d=disparity.reset_index()
        d=d[(d.target==.9)&(d.scaling=='unscaled')]
        assessments[1]['measured_effect']['mean_supported_group_range_difference']=float(d.mondrian_minus_global_range.mean()) if len(d) else None
        assessments[1]['measured_effect']['paired_supported_multigroup_conditions']=len(d)
    write_json(out/'hypothesis_assessment.json',assessments)
    probability=metrics[(metrics.target==.9)&(metrics.method=='global')].groupby(['model','scaling'])[
        ['nll','brier_multiclass_sum','ece','coverage','mean_set_size']].mean()
    probability.to_csv(out/'temperature_comparison.csv')
    write_handoff(out,summary,comparisons,matched_overview,assessments,cfg)
    figures(out,summary,comparisons,group_summary,class_summary,metrics,frame,cfg)
    profiles=[json.loads((out/f'profile_seed{s}.json').read_text()) for s in cfg['seeds']]
    complete={'status':'complete','experiment':'E5','seeds':cfg['seeds'],'scenarios':summary.scenario.nunique(),
        'metric_rows':len(metrics),'outcome_rows':len(frame),'unique_evaluation_rows':len(row_ids),
        'final_calibration_used':False,'locked_test_used':False,'intervals':cfg['interval_scope'],
        'seed_execution_seconds':sum(p['elapsed_seconds'] for p in profiles),
        'analysis_seconds':time.perf_counter()-start,'hypotheses':assessments}
    write_json(out/'completion.json',complete)
    print(json.dumps(complete,indent=2),flush=True)


def write_handoff(out,summary,comparisons,overview,hypotheses,cfg):
    table=overview[(overview.target==.95)&(overview.scaling=='unscaled')]
    lines=['# E5 development reliability findings', '',
        'Exploratory evaluation on a fixed stratified 121/121 development split. Existing models use 990 fitting records. '
        'Temperatures use clean 3-fold OOF fitting predictions. No final calibration or test records were used.', '',
        '## 95% nominal coverage: matched-condition overview', '',
        'Equal-weight averages across 24 declared synthetic conditions and ten seeds. '
        'These rates reuse the same 121 original evaluation records; conditions and seeds are not independent agricultural samples.', '',
        '| Model | Method | Coverage | Mean size | Empty rate |',
        '| --- | --- | ---: | ---: | ---: |']
    for row in table.itertuples():
        lines.append(f'| {row.model} | {row.method} | {row.coverage:.4f} | {row.mean_set_size:.4f} | {row.empty_rate:.4f} |')
    lines += ['', '## Hypotheses', '']
    for item in hypotheses:
        lines += [f"- {item['hypothesis']}: **{item['assessment']}**. {json.dumps(item['measured_effect'])}"]
    pairs=pd.read_csv(out/'failure_crop_pairs.csv').head(6)
    lines += ['', '## Common confusing crop pairs (90%, unscaled)', '',
              '| Model | Actual crop | Incorrect top crop | Repeated-example count |',
              '| --- | --- | --- | ---: |']
    for row in pairs.itertuples():
        lines.append(f'| {row.model} | {row.true_label} | {row.top_label} | {row.repeated_record_count} |')
    temp=pd.read_csv(out/'temperature_comparison.csv')
    lines += ['', '## Probability scaling sensitivity', '',
              'Equal-weight descriptive averages over the declared matched/mismatched protocol at 90%, global conformal. '
              'The same evaluation condition can appear under multiple calibration conditions.', '',
              '| Model | Scaling | NLL | Brier | ECE | Coverage | Mean size |',
              '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for row in temp.itertuples():
        lines.append(f'| {row.model} | {row.scaling} | {row.nll:.4f} | {row.brier_multiclass_sum:.4f} | {row.ece:.4f} | {row.coverage:.4f} | {row.mean_set_size:.4f} |')
    lines += ['', '## Uncertainty and assumptions', '',
        'Coverage/size, singleton accuracy, empty/full/abstention intervals and paired method differences use 1,000 '
        'bootstrap draws of original evaluation record IDs, retaining all ten seed outcomes for each ID. '
        'They are conditional on the fitted provisional thresholds and fixed development split. '
        'They do not resample calibration records or include calibration-sample variability. '
        'Intervals are descriptive pointwise 95% intervals without simultaneous multiplicity guarantees. '
        'No aggregate significance claim follows from scanning many conditions.', '',
        'Matching calibration/evaluation corruption mechanisms is necessary here but does not prove exchangeability. '
        'Stratification fixes class quotas, development records were examined previously, and class/group supports are small. '
        'Standard conformal statements require appropriate exchangeability. They do not guarantee each farm, '
        'each exact missingness mask or arbitrary distribution shift. All climate perturbations are synthetic.', '',
        'Mondrian group results separately report original calibration support, evaluation counts, ranks and fallbacks. '
        'Minimum support remains 20. A 99% group with fewer than 99 calibration records has rank overflow '
        'and returns every crop; full sets can also occur with a finite threshold. The 121-row global calibration '
        'can support a finite 99% threshold (rank 121). Empty sets are preserved. Abstention means any size other than one.', '',
        '## Failure investigation', '',
        'See failure_summary.csv for every configuration; representative_failures.csv.gz retains sets and threshold IDs. '
        'failure_crop_pairs.csv counts incorrect top-label confusions among excluded examples at 90%, unscaled. '
        'per_crop_summary.csv identifies low-coverage crops with actual support. Low true-class probabilities '
        'in saved posteriors indicate classifier difficulty; differences between matched and mismatched thresholds '
        'on identical evaluation inputs isolate calibration-condition sensitivity. Completely missing inputs '
        'lose measurement information. Conservative fallbacks and large/full sets flag insufficient group support '
        'or weak probability separation. These are diagnostic associations, not causal field validation.', '',
        '## Acquisition handoff (Prompt 07 not implemented)', '',
        'Carry M4/global/unscaled as a simple comparison reference and M8/global/unscaled as a noise-aware candidate '
        'when assumed measurement variance is available. Retain M7 and Mondrian as ablations. These are exploration '
        'candidates, not a declaration of final superiority. Keep temperature scaling optional; temperatures are '
        'clean-OOF fitted and are not optimized for corrupted conditions or selected from favorable evaluation outcomes.', '',
        'Reusable interfaces are model.predict_proba, ConformalPredictor.predict_sets, set_sizes and thresholds_for. '
        'Saved provisional/ weather-only 90% artifacts are reproducible seed-42 examples, not finalized acquisition policies. '
        'The set-size objective can incorrectly prefer an empty set; Prompt 07 needs a common empty-set safeguard, '
        'identical stopping rules and matched entropy controls. A new measurement can change the probability vector '
        'and Mondrian group, abruptly changing its threshold or disabling a full-label fallback. Set size is not '
        'guaranteed to shrink monotonically. Candidate-input distributions also differ from a fixed weather-only '
        'calibration condition; frozen terminal policies require independent calibration at Prompt 08. '
        'Final thresholds must never feed back into acquisition selection.', '',
        'The conformal interfaces are ready for acquisition experiments with these safeguards. '
        'Final conformal reliability remains unestablished. No acquisition, integrated evaluation or final calibration was run.']
    (out/'FINDINGS_AND_ACQUISITION_HANDOFF.md').write_text('\n'.join(lines),encoding='utf-8')


def assess(s,c,g,cfg):
    primary=s[(s.target==.9)&(s.scaling=='unscaled')].copy()
    primary['matched']=primary.scenario.map(lambda x:x.split('__')[0]==x.split('__')[1])
    matched=primary[primary.matched]
    intervals_contain=((matched.coverage_lo<=.9)&(matched.coverage_hi>=.9))
    unsupported=matched[matched.coverage_hi<.9]
    def effects(label):
        block=c[(c.comparison==label)&(c.target==.9)&(c.scaling=='unscaled')]
        return block
    mondrian=effects('mondrian_minus_global')
    model=effects('model_minus_M4')
    mismatch=effects('mismatched_minus_matched')
    # Within-seed group consistency is descriptive; support and fallback retained.
    eligible=g[(g.target==.9)&(g.scaling=='unscaled')&(g['count']>0)&(g.calibration_support_min>=20)]
    disparity=eligible.groupby(KEY).coverage.agg(lambda x:x.max()-x.min()).reset_index(name='range')
    def record(h,assessment,effect,support,contra,limits):
        return {'hypothesis':h,'assessment':assessment,'measured_effect':effect,
                'supporting_evidence':support,'contradictory_evidence':contra,'limitations':limits,
                'intervals':'See coverage_efficiency_summary.csv and paired_comparisons.csv for condition-specific 95% intervals.'}
    useful=model[model.comparable_useful_coverage]
    return [
        record('H2a','mixed',{'matched_configurations':len(matched),
            'intervals_containing_nominal':int(intervals_contain.sum()),
            'intervals_entirely_below_nominal':len(unsupported),
            'coverage_range':[float(matched.coverage.min()),float(matched.coverage.max())]},
            matched.nlargest(3,'coverage')[['scenario','model','method','coverage','mean_set_size']].to_dict('records'),
            matched.nsmallest(3,'coverage')[['scenario','model','method','coverage','coverage_lo','coverage_hi']].to_dict('records'),
            'Conditional intervals cannot establish marginal validity across calibration samples; full sets can be uninformative.'),
        record('H2b','mixed',{'mean_coverage_difference':float(mondrian.coverage_difference.mean()),
            'mean_set_size_difference':float(mondrian.mean_set_size_difference.mean()),
            'supported_group_configurations':len(disparity)},
            mondrian.nlargest(3,'coverage_difference')[['scenario','model','coverage_difference','mean_set_size_difference']].to_dict('records'),
            mondrian.nsmallest(3,'coverage_difference')[['scenario','model','coverage_difference','mean_set_size_difference']].to_dict('records'),
            'Coverage gains through sparse-group full-label fallbacks must be distinguished from ordinary group calibration.'),
        record('H2c','mixed',{'comparable_coverage_pairs':len(useful),
            'smaller_set_pairs':int((useful.mean_set_size_difference<0).sum()),
            'larger_set_pairs':int((useful.mean_set_size_difference>0).sum()),
            'mean_set_difference_comparable':float(useful.mean_set_size_difference.mean()) if len(useful) else None},
            useful.nsmallest(3,'mean_set_size_difference')[['scenario','model','method','mean_set_size_difference','coverage_difference']].to_dict('records'),
            useful.nlargest(3,'mean_set_size_difference')[['scenario','model','method','mean_set_size_difference','coverage_difference']].to_dict('records'),
            'Descriptive comparability gate: coverage difference <=.02 and both coverage rates >= nominal-.02; no universal superiority.'),
        record('H2d',('supportive' if (mismatch.coverage_hi_difference<0).any() and mismatch.coverage_difference.mean()<0 else 'mixed'),
            {'mean_mismatched_minus_matched_coverage':float(mismatch.coverage_difference.mean()),
            'degraded_pairs':int((mismatch.coverage_difference<0).sum()),
            'intervals_below_zero':int((mismatch.coverage_hi_difference<0).sum())},
            mismatch.nsmallest(3,'coverage_difference')[['scenario','model','method','coverage_difference','coverage_lo_difference','coverage_hi_difference']].to_dict('records'),
            mismatch.nlargest(3,'coverage_difference')[['scenario','model','method','coverage_difference','mean_set_size_difference']].to_dict('records'),
            'Synthetic stress tests only; arbitrary mismatch has no standard distribution-free guarantee.')]


def figures(out,s,c,g,classes,metrics,frame,cfg):
    folder=out/'figures';folder.mkdir(exist_ok=True)
    s=s.copy();s['label']=s.model.str[:2]+' '+s.method
    base=s[(s.scaling=='unscaled')&(s.target==.9)]
    matched=base[base.scenario.map(lambda x:x.split('__')[0]==x.split('__')[1])]
    def save(fig,name):
        fig.tight_layout();fig.savefig(folder/(name+'.png'),dpi=150);plt.close(fig)
    # Every plot below uses saved measured tables/outcomes loaded by analyze().
    fig,ax=plt.subplots(figsize=(7,5))
    for label,b in s[s.scaling=='unscaled'].groupby('label'):
        vals=b[b.scenario.map(lambda x:x.split('__')[0]==x.split('__')[1])].groupby('target').coverage.mean()
        ax.plot(vals.index,vals.values,'o-',label=label)
    ax.plot([.8,1],[.8,1],'k--');ax.set(xlabel='Nominal coverage',ylabel='Mean empirical coverage across matched conditions')
    ax.legend(fontsize=7);save(fig,'01_nominal_empirical')
    for family,field,filename in [('MCAR','coverage','02_coverage_missingness'),('noise','coverage','03_coverage_noise'),
            ('MCAR','mean_set_size','04_size_missingness'),('noise','mean_set_size','05_size_noise')]:
        fig,ax=plt.subplots(figsize=(7,5))
        for label,b in matched.groupby('label'):
            b=b[b.scenario.str.startswith(family)].copy()
            b['rate']=b.scenario.str.split('__').str[0].str.extract(r'(\d+)').astype(float)/100
            b=b.sort_values('rate');ax.plot(b.rate,b[field],'o-',label=label)
        ax.set(xlabel=family+' multiplier/rate',ylabel=field);ax.legend(fontsize=7);save(fig,filename)
    fig,ax=plt.subplots(figsize=(7,5))
    for label,b in base.groupby('label'): ax.scatter(b.mean_set_size,b.coverage,label=label,s=18)
    ax.axhline(.9,color='black',ls='--');ax.set(xlabel='Mean set size',ylabel='Empirical coverage');ax.legend(fontsize=7)
    save(fig,'06_coverage_size_tradeoff')
    fig,ax=plt.subplots(figsize=(6,5))
    p=base.pivot(index=['scenario','model'],columns='method',values='coverage')
    ax.scatter(p['global'],p['mondrian']);ax.plot([0,1],[0,1],'k--');ax.set(xlabel='Global coverage',ylabel='Mondrian coverage')
    save(fig,'07_global_mondrian')
    def heat(data,index,columns,value,name,title):
        table=data.pivot_table(index=index,columns=columns,values=value,aggfunc='mean')
        fig,ax=plt.subplots(figsize=(10,max(4,len(table)*.16)))
        im=ax.imshow(table,vmin=0,vmax=1,aspect='auto',cmap='viridis')
        ax.set_xticks(range(len(table.columns)),table.columns,rotation=90)
        ax.set_yticks(range(len(table)),[str(i) for i in table.index],fontsize=6)
        ax.set_title(title);fig.colorbar(im,ax=ax);save(fig,name)
    gg=g[(g.target==.9)&(g.scaling=='unscaled')].copy()
    gg['configuration']=gg.scenario+' '+gg.model.str[:2]+' '+gg.method
    heat(gg,'configuration','group','coverage','08_group_coverage','Coverage by observation group; see group support tables')
    fig,ax=plt.subplots(figsize=(9,5))
    mismatch=c[(c.comparison=='mismatched_minus_matched')&(c.target==.9)&(c.scaling=='unscaled')]
    mismatch.groupby('scenario').coverage_difference.mean().plot.barh(ax=ax)
    ax.set_xlabel('Mean mismatched minus matched coverage');save(fig,'09_calibration_mismatch')
    primary_rows=frame[(frame.target==.9)&(frame.scaling=='unscaled')].copy()
    primary_rows['type']=np.select([primary_rows.set_size==0,primary_rows.set_size==1,primary_rows.set_size==22],
                                   ['empty','singleton','full'],default='multi_label')
    table=set_type_distribution(primary_rows)
    fig,ax=plt.subplots(figsize=(8,5));table.plot.bar(stacked=True,ax=ax);ax.set_ylabel('Fraction of repeated evaluation examples')
    save(fig,'10_set_type_distribution')
    bins=pd.read_csv(out/'probability_bins_all.csv.gz')
    bins=bins[(bins.target==.9)&(bins.method=='global')].drop_duplicates(['seed','scenario','model','scaling','bin'])
    bins['correct']=bins['count']*bins.accuracy.fillna(0);bins['conf_sum']=bins['count']*bins.confidence.fillna(0)
    bins=bins.groupby(['model','scaling','bin'],as_index=False)[['count','correct','conf_sum']].sum()
    fig,ax=plt.subplots(figsize=(7,5))
    for (model,scaling),b in bins.groupby(['model','scaling']):
        b=b[b['count']>0];ax.plot(b.conf_sum/b['count'],b.correct/b['count'],'o-',label=model[:2]+' '+scaling)
    ax.plot([0,1],[0,1],'k--');ax.set(xlabel='Mean top-label confidence',ylabel='Top-label accuracy');ax.legend(fontsize=7)
    save(fig,'11_probability_reliability')
    probability=metrics[(metrics.target==.9)&(metrics.method=='global')].groupby(['model','scaling'])[
        ['nll','brier_multiclass_sum','ece','coverage','mean_set_size']].mean()
    probability.to_csv(out/'temperature_comparison.csv')
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,col in zip(axes,['nll','brier_multiclass_sum','ece']):
        probability[col].unstack().plot.bar(ax=ax,title=col);ax.tick_params(axis='x',labelsize=7)
    save(fig,'12_temperature_comparison')
    cc=classes[(classes.target==.9)&(classes.scaling=='unscaled')].copy()
    cc['configuration']=cc.scenario+' '+cc.model.str[:2]+' '+cc.method
    heat(cc,'configuration','class','coverage','13_per_crop_coverage','Per-crop empirical coverage')
    fig,ax=plt.subplots(figsize=(9,5))
    for (model,method),b in primary_rows.groupby(['model','method'],observed=True):
        counts=b.set_size.value_counts(normalize=True).sort_index();ax.plot(counts.index,counts.values,'o-',label=model[:2]+' '+method)
    ax.set(xlabel='Prediction-set size',ylabel='Fraction');ax.legend(fontsize=7);save(fig,'14_size_distribution')
    fail=pd.read_csv(out/'failure_summary.csv')
    fail=fail[(fail.target==.9)&(fail.scaling=='unscaled')].groupby(['model','method'])[['excluded','empty','wrong_singleton','large_set']].sum()
    fig,ax=plt.subplots(figsize=(9,5));fail.plot.bar(ax=ax);ax.set_ylabel('Repeated-record counts across conditions and seeds')
    save(fig,'15_prediction_failures')
