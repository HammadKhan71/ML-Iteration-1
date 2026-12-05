"""Measured Prompt 07 pilot analysis and numerical sampler verification."""
import gzip
import json
import time
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from phase2.src.acquisition import (SOIL,FEATURES,PublicState,ConditionalGaussianSampler,
    clean_json,guarded_set_loss,canonical_trace)
from phase2.src.gaussian import MarginalGaussianClassifier
from phase2.src.foundation import write_json

GROUP=['variant','scenario','model','method','target','cost_schedule','budget','policy']


def numerical_verification(out):
    rng=np.random.default_rng(6)
    model=MarginalGaussianClassifier('full',standardize=False).fit(rng.normal(size=(60,7)),['a']*30+['b']*30)
    cov=np.eye(7)*2;cov[0,1]=cov[1,0]=.7;cov[0,3]=cov[3,0]=.8;cov[1,3]=cov[3,1]=.4
    model.covariances_=np.array([cov,cov*1.2]);model.means_=np.array([np.zeros(7),np.ones(7)*1.5])
    model.class_prior_=np.array([.25,.75]);model.log_class_prior_=np.log(model.class_prior_)
    mask=np.zeros(7,bool);mask[3]=True
    state=PublicState(np.where(mask,1.1,np.nan),mask,np.where(mask,.4,0),np.ones(7)*.2,0,(),())
    sampler=ConditionalGaussianSampler(model)
    means,covs,_=sampler.parameters(state,(0,1))
    gain=cov[np.ix_([0,1],[3])]@np.linalg.inv(cov[np.ix_([3],[3])]+np.array([[.4]]))
    reference_mean=(gain@np.array([1.1])).ravel()
    reference_cov=cov[:2,:2]-gain@cov[np.ix_([3],[0,1])]+np.eye(2)*.2
    mean_error=float(np.max(np.abs(means[0]-reference_mean)))
    covariance_error=float(np.max(np.abs(covs[0]-reference_cov)))
    samples,codes=sampler.sample(state,(0,1),80000,42,model.class_prior_)
    expected_mean=model.class_prior_@means
    expected_cov=sum(w*(c+np.outer(m-expected_mean,m-expected_mean)) for w,m,c in zip(model.class_prior_,means,covs))
    empirical_mean_error=float(np.max(np.abs(samples.mean(0)-expected_mean)))
    empirical_cov_error=float(np.max(np.abs(np.cov(samples,rowvar=False)-expected_cov)))
    assert mean_error<1e-10 and covariance_error<1e-10
    assert empirical_mean_error<.04 and empirical_cov_error<.06
    record={'status':'passed','scope':'analytical synthetic fixture, not agricultural evaluation',
        'conditional_mean_max_abs_error':mean_error,'conditional_covariance_max_abs_error':covariance_error,
        'mixture_moment_samples':80000,'mixture_mean_max_abs_error':empirical_mean_error,
        'mixture_covariance_max_abs_error':empirical_cov_error,
        'class_1_fraction':float((codes==1).mean()),'expected_class_1_fraction':.75,
        'joint_conditional_covariance':covs[0].tolist(),'empirical_mixture_covariance':np.cov(samples,rowvar=False).tolist()}
    write_json(out/'conditional_sampling_verification.json',record)
    return record


def aggregate(frame,classes):
    rows=[]
    for keys,data in frame.groupby(GROUP,dropna=False,sort=True):
        singleton=int(data.singleton.sum());correct=int(data['correct'].sum())
        rows.append({**dict(zip(GROUP,keys)),'episodes':len(data),'unique_records':data.row_id.nunique(),
            'correct_count':correct,'point_accuracy':correct/len(data),
            'macro_f1':f1_score(data.true_label,data.point_prediction,labels=classes,average='macro',zero_division=0),
            'covered_count':int(data.covered.sum()),'provisional_coverage':float(data.covered.mean()),
            'mean_set_size':float(data.set_size.mean()),'empty_count':int(data['empty'].sum()),
            'empty_rate':float(data['empty'].mean()),'singleton_count':singleton,
            'singleton_correct_count':int(data.singleton_correct.sum()),
            'singleton_accuracy':float(data.singleton_correct.sum()/singleton) if singleton else None,
            'mean_cost':float(data.cost.mean()),'mean_purchased_measurements':float(data.purchased_measurements.mean()),
            'runtime_per_decision':float(data.decision_seconds.sum()/data.decisions.sum()),
            'runtime_per_episode':float(data.decision_seconds.mean()),
            'threshold_changes':int(data.threshold_changes.sum()),'provisional_only':True})
    return pd.DataFrame(rows)


def report(out,cfg):
    start=time.perf_counter()
    numerical_verification(out)
    frame=pd.read_csv(out/'pilot_episode_evaluation.csv')
    extra=pd.read_csv(out/'limited_sensitivities.csv')
    classes=json.loads((out/'provisional'/f'{cfg["primary_model"]}_global_90_clean.json').read_text())['classes']
    summary=aggregate(frame,classes)
    summary.to_csv(out/'pilot_comparisons.csv',index=False)
    controlled=frame[(frame.cost_schedule=='B')&(frame.budget==7)&frame.policy.isin(cfg['sensitivity_policies'])]
    controlled_summary=aggregate(controlled,classes)
    controlled_summary.to_csv(out/'controlled_model_method_comparisons.csv',index=False)
    write_json(out/'cost_schedules.json',{'schedules':cfg['cost_schedules'],'overlap_rule':cfg['bundle_rule'],
        'units':'synthetic relative units','full_cost_weather_start':{'A':4,'B':11,'C':8}})
    write_json(out/'numerical_verification.json',{'conditional_sampler':'conditional_sampling_verification.json',
        'analytic_checks_passed':True,'empty_set_penalty':23,'class_count':22,
        'empty_loss_exceeds_every_nonempty_cardinality':23>22,
        'budget_and_duplicate_accounting':'Audited across all saved traces in verification.json',
        'mathematical_unit_tests':'test_results.xml'})
    penalty=extra[extra.variant=='empty_penalty'].groupby(['scenario','method','empty_penalty'],as_index=False).agg(
        episodes=('row_id','size'),accuracy=('correct','mean'),coverage=('covered','mean'),
        mean_size=('set_size','mean'),empty_rate=('empty','mean'),cost=('cost','mean'))
    penalty.to_csv(out/'empty_penalty_comparison.csv',index=False)
    stops=frame.groupby(GROUP+['stop_reason']).size().reset_index(name='count')
    stops.to_csv(out/'stop_reason_summary.csv',index=False)
    comparisons=[]
    primary=frame[frame.variant=='primary']
    for keys,data in primary.groupby(['scenario','cost_schedule','budget']):
        a=data[data.policy=='A8'].set_index('row_id').sort_index()
        for name in ['A2','A4','A5','A6','A7']:
            b=data[data.policy==name].set_index('row_id').sort_index()
            if not a.index.equals(b.index): raise ValueError('Unpaired acquisition comparison')
            differences={column:float(a[column].astype(float).mean()-b[column].astype(float).mean())
                         for column in ['correct','covered','set_size','empty','cost','purchased_measurements']}
            comparisons.append({'scenario':keys[0],'cost_schedule':keys[1],'budget':keys[2],
                                'proposed':'A8','comparator':name,'paired_original_records':len(a),
                                **{name+'_difference':value for name,value in differences.items()}})
    paired=pd.DataFrame(comparisons);paired.to_csv(out/'A8_paired_pilot_differences.csv',index=False)
    confidence=json.loads((out/'confidence_selection.json').read_text())
    transitions=[];frequencies=[];evolutions=[];examples=[];reasons=[];selections=[]
    replay_hashes=[]
    with gzip.open(out/'pilot_traces.jsonl.gz','rt',encoding='utf-8') as handle:
        for line in handle:
            trace=json.loads(line);meta=trace['metadata'];is_primary=meta['variant']=='primary'
            if meta['cost_schedule']=='B' and meta['budget']==7 and trace['policy'] in ['A5','A6','A8']:
                path=[step['action'] for step in trace['steps'] if step['action'] is not None]
                selections.append({'row_id':meta['row_id'],'scenario':meta['scenario'],'model':meta['model'],
                    'method':meta['method'],'target':meta['target'],'policy':trace['policy'],
                    'first_action':path[0] if path else 'STOP','action_sequence':json.dumps(path)})
            for step in trace['steps']:
                if is_primary and step['action'] is not None:
                    for feature in step['purchase']['new_features']:
                        frequencies.append({**meta,'policy':trace['policy'],'feature':feature})
                if step['action'] is not None:
                    counts=step['observation_count_transition'];before=step['current']['threshold'];after=step['updated_prediction']['threshold']
                    def group(n): return 'G1' if n<=2 else ('G2' if n<=4 else 'G3')
                    transitions.append({**meta,'policy':trace['policy'],'step':step['step'],
                        'before_group':group(counts[0]),'after_group':group(counts[1]),
                        'threshold_changed':step['threshold_changed'],'before_threshold':before,'after_threshold':after,
                        'selected_action':step['action']})
            # Identify singleton no-positive-utility stops below the confidence cutoff.
            cutoff=confidence[meta['scenario']+'|'+meta['model']]['cutoff']
            terminal=trace['steps'][-1]['current'];size=len(trace['terminal_set'])
            reasons.append({**meta,'policy':trace['policy'],'empty_terminal':size==0,
                'singleton_below_confidence_no_utility':trace['stop_reason']=='no_positive_expected_utility' and size==1
                    and (cutoff is None or max(terminal['probabilities'])<cutoff),
                'terminal_size':size,'stop_reason':trace['stop_reason']})
            if is_primary and meta['cost_schedule']=='B' and meta['budget']==7:
                for step in trace['steps']:
                    current=step['current'];cost=meta['budget']-step['state']['remaining_budget']
                    evolutions.append({'row_id':meta['row_id'],'scenario':meta['scenario'],'policy':trace['policy'],
                        'step':step['step'],'cumulative_cost':cost,'set_size':current['size'],
                        'guarded_loss':current['guarded_loss'],'max_probability':max(current['probabilities'])})
                if trace['policy'] in ['A6','A8']:
                    examples.append(trace)
            if 'true_label' in trace or 'true_label' in meta: raise ValueError('Evaluation label leaked into trace metadata')
            replay_hashes.append({'row_id':meta['row_id'],'policy':trace['policy'],
                'hash':__import__('hashlib').sha256(canonical_trace(trace).encode()).hexdigest()})
    pd.DataFrame(transitions).drop(columns=['physical_spec']).to_csv(out/'group_threshold_transitions.csv',index=False)
    pd.DataFrame(frequencies).drop(columns=['physical_spec']).to_csv(out/'measurement_acquisition_frequency.csv',index=False)
    pd.DataFrame(evolutions).to_csv(out/'set_evolution.csv',index=False)
    pd.DataFrame(reasons).drop(columns=['physical_spec']).to_csv(out/'empty_and_singleton_failures.csv',index=False)
    # Compare global and Mondrian selected actions in the matched sensitivity episodes.
    actions=frame[frame.variant=='sensitivity'][['row_id','scenario','model','method','target','policy','threshold_changes']]
    actions.to_csv(out/'mondrian_episode_transition_counts.csv',index=False)
    select=pd.DataFrame(selections)
    pair_keys=['row_id','scenario','model','target','policy']
    global_actions=select[select.method=='global'].drop(columns='method')
    mondrian_actions=select[select.method=='mondrian'].drop(columns='method')
    action_comparison=global_actions.merge(mondrian_actions,on=pair_keys,suffixes=('_global','_mondrian'),validate='one_to_one')
    action_comparison['first_action_disagrees']=action_comparison.first_action_global!=action_comparison.first_action_mondrian
    action_comparison['sequence_disagrees']=action_comparison.action_sequence_global!=action_comparison.action_sequence_mondrian
    action_comparison.to_csv(out/'global_mondrian_action_comparisons.csv',index=False)
    bad=primary[(primary.covered==False)|(primary['empty']==True)|(primary['correct']==False)]
    bad.to_csv(out/'unsuccessful_pilot_episodes.csv',index=False)
    selected_examples=[]
    lookup=frame.set_index(['variant','scenario','model','method','target','cost_schedule','budget','row_id','policy'])
    for trace in examples:
        m=trace['metadata'];key=tuple(m[k] for k in ['variant','scenario','model','method','target','cost_schedule','budget','row_id'])+(trace['policy'],)
        label=lookup.loc[key,'true_label']
        status='successful' if label in trace['terminal_set'] and trace['terminal_prediction']==label else 'unsuccessful'
        if sum(t['evaluation_status']==status and t['policy']==trace['policy'] for t in selected_examples)<2:
            # The true label stays in the evaluation CSV, not in the trace.
            selected_examples.append({**trace,'evaluation_status':status})
    write_json(out/'representative_traces.json',selected_examples)
    # Ensure row evaluations match the saved label-free traces.
    actual_hashes=frame.canonical_trace_sha256.tolist()
    if actual_hashes!=[r['hash'] for r in replay_hashes]: raise ValueError('Saved trace/evaluation mismatch')
    xml=ET.parse(out/'test_results.xml').find('.//testsuite')
    if int(xml.attrib['failures']) or int(xml.attrib['errors']): raise ValueError('Tests failed')
    write_json(out/'hidden_information_isolation.json',{'status':'passed','ordinary_trace_labels_absent':True,
        'spy_test':'test_public_state_and_policy_spy_isolate_hidden_values_and_labels',
        'label_spy_test':'test_ordinary_episode_harness_does_not_read_true_label',
        'oracle_test':'test_oracle_isolation_and_optimistic_reference_replay',
        'data_access_test':'test_actual_development_roles_and_provisional_isolation',
        'note':'Tests enforce an application interface boundary, not a hostile Python-process security sandbox'})
    mc=pd.read_csv(out/'monte_carlo_sensitivity.csv')
    stability=mc.groupby(['row_id','scenario','samples','policy','action'],as_index=False).utility.agg(['mean','std']).reset_index()
    stability.to_csv(out/'mc_within_state_utility_stability.csv',index=False)
    decisions=mc.drop_duplicates(['row_id','scenario','replicate','samples','policy'])
    agreement=decisions.groupby(['policy','samples'],as_index=False).agg(
        decision_cases=('row_id','size'),action_agreement_256=('action_agreement_256','mean'),
        mean_batch_seconds=('candidate_batch_seconds','mean'))
    agreement.to_csv(out/'mc_sample_count_summary.csv',index=False)
    figures(out,summary,primary,paired,pd.DataFrame(evolutions),pd.DataFrame(frequencies),selected_examples)
    write_findings(out,cfg,summary,paired,pd.DataFrame(reasons))
    record={'status':'complete','scope':'Prompt07 implementation and LIMITED development pilot only',
        'tests_passed':int(xml.attrib['tests']),'policy_ids':sorted(frame.policy.unique().tolist()),
        'primary_pilot_episodes':len(primary),'model_method_sensitivity_episodes':int((frame.variant=='sensitivity').sum()),
        'extra_sensitivity_episodes':len(extra),'unique_pilot_records':frame.row_id.nunique(),
        'static_subset_rows':len(pd.read_csv(out/'static_all_16_subsets.csv')),'figures':8,
        'pilot_wall_seconds':float(pd.read_csv(out/'runtime_benchmarks.csv').wall_seconds.sum()),
        'report_seconds':time.perf_counter()-start,'final_calibration_used':False,'locked_test_used':False,
        'full_E6_E7_run':False,'sampling_mathematically_verified':True,
        'ready_for_final_integrated_validation':True}
    write_json(out/'completion.json',record);print(json.dumps(record,indent=2),flush=True)


def write_findings(out,cfg,s,paired,reasons):
    primary=s[s.variant=='primary']
    overview=primary.groupby('policy').agg(point_accuracy=('point_accuracy','mean'),
        macro_f1=('macro_f1','mean'),provisional_coverage=('provisional_coverage','mean'),
        mean_set_size=('mean_set_size','mean'),empty_rate=('empty_rate','mean'),mean_cost=('mean_cost','mean'))
    overview.to_csv(out/'primary_pilot_overview.csv')
    lines=['# Prompt 07 acquisition implementation and pilot', '',
        'All three contributions are implemented. These are limited exploratory development results, not final E6/E7 validation. '
        'Threshold fitting uses 121 development rows; static/confidence selection uses 99 separate development rows; '
        'the pilot has one record per class (22 original records), reused over configurations. Final calibration and test are unused.', '',
        '## Primary pilot averages', '',
        'Equal-weight average across clean/noisy scenarios, three synthetic relative-cost schedules and five budgets per schedule. '
        'Costs are relative units; schedules have different scales. This overview includes zero budgets and the full-or-none A0 baseline. '
        'Use budget/scenario tables for fair cost-effectiveness comparisons. Point accuracy is computed even when the application abstains.', '',
        '| Policy | Point accuracy | Provisional coverage | Mean set size | Empty rate | Mean cost |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for policy,r in overview.iterrows():
        lines.append(f'| {policy} | {r.point_accuracy:.4f} | {r.provisional_coverage:.4f} | {r.mean_set_size:.4f} | {r.empty_rate:.4f} | {r.mean_cost:.4f} |')
    lines += ['', '## Proposed policy versus comparators', '']
    for name,rows in paired.groupby('comparator'):
        lines.append(f'- A8 minus {name}: accuracy {rows.correct_difference.mean():+.4f}, provisional coverage '
            f'{rows.covered_difference.mean():+.4f}, set size {rows.set_size_difference.mean():+.4f}, '
            f'cost {rows.cost_difference.mean():+.4f}; lower accuracy in {int((rows.correct_difference<0).sum())}/{len(rows)} budget/scenario cells.')
    lines += ['', 'These averages are descriptive trade-offs. Lower costs or smaller sets do not establish superiority when true crops are excluded more often. '
        'A9 knows labels and realized future measurements and is an isolated optimistic reference, not a deployable policy.', '',
        '## Declared mechanics and limitations', '',
        '- Primary M8/global/unscaled uses 90% nominal provisional sets; 95%, M4/M7 and Mondrian are retained as limited sensitivities. '
        'Temperature sensitivity is disabled by predeclaration after its poor E5 results; the engine accepts an optional scaler.',
        '- The global threshold is fixed within each episode. Mixture calibration spans all 16 weather-plus-soil masks with one score per calibration record. '
        'It does not calibrate the adaptive trajectory or every mask separately. Balanced mask quotas and prior development reuse further qualify exchangeability.',
        '- Synthetic noisy measurements use 0.1 fitting-standard-deviation errors in initial and purchased measurements. '
        'The same latent record and pre-drawn future realization are shared across policies and action orders. '
        'Shifted sensitivity adds 2 C before corruption and keeps the original crop label; this is not a field counterfactual validation. '
        'There is no automatic replacement of a noisy reading with a clean one.',
        '- A/B costs are (1,1,1,1) and (4,3,3,1). C adds an NPK bundle at cost 7, plus pH at 1. '
        'Overlap costs equal 7 times the sum of individual costs of newly revealed NPK features divided by 10. '
        'Already observed features are never purchased or charged again. All 16 exact subsets remain reachable via individual actions. '
        'A discounted full C acquisition costs 8. No rupee or field-savings claim is made.',
        '- The conditional sampler uses Gaussian mixture posterior weights, noisy-observation covariance and future measurement variance, joint bundle draws, '
        'symmetry correction and controlled Cholesky jitter. M4/M7 are explicit noise-ignorant baselines in both posterior and conditional sampler. '
        'M8 includes assumed variance, matched to the simulated sensor specification. Predictive distributions can be misspecified under MNAR or other shifts.',
        '- All adaptive policies use the same development-screened confidence threshold and budget rules. '
        'Empty sets cannot trigger confidence or singleton success. A6/A8 share model, sampler, MC count, draws, costs, safeguards and stopping implementation. '
        'Both may stop for no positive expected utility according to their own objective. A7 omits cost normalization. '
        'Entropy uses natural logs and an empty-set loss of log(22)+1; set loss uses 23 for empty and otherwise cardinality.',
        '- Singleton stopping is disabled in the primary configuration, but guarded cardinality has minimum nonempty loss 1. '
        'Therefore A8 can still stop at a singleton through no-positive-utility even below the confidence cutoff. '
        'This objective does not optimize correctness within singleton states. Counts are saved in empty_and_singleton_failures.csv.',
        '- A0 buys all measurements only when affordable, otherwise buys none and records full_unaffordable. '
        'A1 always buys none. A5 completes its development-selected exact subset without adaptive confidence/utility stopping. '
        'A9 completes its privileged plan. These exceptions prevent silently redefining the baselines.',
        '- A9 is optimistic for its declared correctness/inclusion and cost objective, not an upper bound on every individual metric. '
        'If no correct included set is achievable, its tie order can prefer a cheap abstention over an expensive correct point with an empty set.',
        '- Static subsets maximize selection accuracy, then macro F1, then minimize guarded set loss and cost with deterministic subset ties. '
        'Confidence cutoffs require at least 20 selection records and 95% observed selection accuracy; this is a development screen, not an individual guarantee.',
        '- MC sensitivity uses nested common draws at 32/64/100/128/256 samples and compares decisions, including STOP, with the 256 reference. '
        'That reference is not exact expected utility. Repeated seeds are not new agricultural datasets. '
        'Reported cold MC decision timings avoid giving A8 an artificial speed advantage from A6 warming the shared candidate cache.',
        '- Global versus Mondrian action and threshold transitions are retained. Moving between groups can abruptly alter thresholds and utilities. '
        'G1 has no support in the weather-plus-soil mixture and uses the existing full-label fallback for all-missing initial sensitivities.', '',
        '## Prompt 08 candidate freeze', '',
        'candidate_freeze.json records pre-pilot choices, threshold/model/source hashes, static selections, costs and stopping rules. '
        'It is a candidate declaration, not authorization to evaluate final data. Retain M8/global/unscaled as the prespecified candidate, '
        'A6 entropy and A5 static as strong controls, and M4/M7/Mondrian as ablations even when they beat A8. '
        'Freeze any final policy and scenario decisions before Prompt 08 terminal-output calibration. '
        'Each policy/budget/stopping/condition needs appropriate independent terminal calibration. '
        'Final thresholds must not influence acquisition decisions.', '',
        'The implementation is ready for final integrated experimental validation. Intermediate prediction sets and pilot coverage remain provisional. '
        'No individual-farm or arbitrary-shift coverage guarantee is claimed. No final calibration, locked-test predictions, final E6/E7 studies or dashboard work occurred.']
    (out/'FINDINGS_AND_FINAL_EVALUATION_HANDOFF.md').write_text('\n'.join(lines),encoding='utf-8')


def figures(out,summary,primary,paired,evolution,frequency,examples):
    folder=out/'figures';folder.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout();fig.savefig(folder/(name+'.png'),dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    if len(evolution):
        for policy,data in evolution[evolution.scenario=='noisy'].groupby('policy'):
            if policy not in ['A1','A5','A6','A8','A9']: continue
            values=data.groupby('step')[['set_size','guarded_loss']].mean()
            axes[0].plot(values.index,values.set_size,'o-',label=policy)
            axes[1].plot(values.index,values.guarded_loss,'o-',label=policy)
    axes[0].set(xlabel='Decision step (surviving episodes)',ylabel='Mean provisional set size')
    axes[1].set(xlabel='Decision step (surviving episodes)',ylabel='Mean guarded loss')
    axes[0].legend();save(fig,'01_prediction_set_evolution')
    chosen=frequency[(frequency.scenario=='noisy')&(frequency.cost_schedule=='B')&(frequency.budget==7)]
    table=pd.crosstab(chosen.policy,chosen.feature).reindex(index=[f'A{i}' for i in range(10)],
        columns=['N','P','K','ph'],fill_value=0)/22
    fig,ax=plt.subplots(figsize=(9,4));table.plot.bar(ax=ax);ax.set_ylabel('Acquisition fraction (22 records)')
    save(fig,'02_measurement_frequency')
    s=summary[(summary.variant=='primary')&(summary.scenario=='noisy')]
    for column,name,label in [('mean_set_size','03_cost_set_size','Mean provisional set size'),
            ('provisional_coverage','04_cost_coverage','Provisional empirical coverage'),
            ('point_accuracy','05_cost_accuracy','Point accuracy (including abstentions)')]:
        fig,axes=plt.subplots(1,3,figsize=(14,4),sharey=True)
        for ax,(cost,data) in zip(axes,s.groupby('cost_schedule')):
            for policy,b in data.groupby('policy'):
                b=b.sort_values('budget');ax.plot(b.mean_cost,b[column],'o-',label=policy,alpha=.8)
            ax.set(xlabel='Mean cost in synthetic relative units',ylabel=label,title='Schedule '+cost)
        axes[-1].legend(fontsize=6,ncol=2);save(fig,name)
    cold=pd.read_csv(out/'cold_decision_runtime.csv')
    totals=primary.groupby('policy')[['decision_seconds','decisions']].sum()
    warm=totals.decision_seconds/totals.decisions
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    warm.plot.bar(ax=axes[0]);axes[0].set(ylabel='Seconds per decision',title='Observed wall timing; shared caches')
    cold.groupby('policy').cold_seconds.mean().plot.bar(ax=axes[1]);axes[1].set(ylabel='Seconds per initial decision',title='Fresh candidate/conditional caches')
    save(fig,'06_policy_runtime')
    mc=pd.read_csv(out/'monte_carlo_sensitivity.csv')
    decisions=mc.drop_duplicates(['row_id','scenario','replicate','samples','policy'])
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for policy,data in decisions.groupby('policy'):
        b=data.groupby('samples').action_agreement_256.mean();axes[0].plot(b.index,b.values,'o-',label=policy)
    runtime=decisions.groupby('samples').candidate_batch_seconds.mean();axes[1].plot(runtime.index,runtime.values,'o-')
    mc['squared_error']=(mc.utility-mc.reference_utility_256)**2
    for policy,data in mc.groupby('policy'):
        b=data.groupby('samples').squared_error.mean().pow(.5);axes[2].plot(b.index,b.values,'o-',label=policy)
    axes[0].set(xlabel='MC samples',ylabel='Action/STOP agreement with 256');axes[0].legend()
    axes[1].set(xlabel='MC samples',ylabel='Seconds for candidate batch')
    axes[2].set(xlabel='MC samples',ylabel='Utility RMSE versus 256');axes[2].legend()
    save(fig,'07_monte_carlo_sensitivity')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,status in zip(axes,['successful','unsuccessful']):
        for trace in [t for t in examples if t['evaluation_status']==status]:
            x=[s['state']['remaining_budget'] for s in trace['steps']]
            x=[trace['metadata']['budget']-v for v in x]
            y=[s['current']['size'] for s in trace['steps']]
            ax.plot(x,y,'o-',label=f"{trace['policy']} row {trace['metadata']['row_id']}")
        ax.set(xlabel='Cumulative acquisition cost',ylabel='Provisional set size',title=status.title())
        if ax.lines: ax.legend(fontsize=7)
    save(fig,'08_representative_traces')
