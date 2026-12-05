"""Prompt 07 implementation/smoke/pilot only; not final E6/E7 experiments."""
import argparse
import gzip
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, f1_score
from threadpoolctl import threadpool_limits

from phase2.src.acquisition import (FEATURES,SOIL,WEATHER,CostSchedule,MeasurementEnvironment,
    AcquisitionEngine,OrdinaryPolicy,StopRules,PublicState,all_subsets,stable_seed,
    run_episode,canonical_trace,guarded_set_loss,clean_json,pick_candidate)
from phase2.src.acquisition_oracle import OraclePolicy,oracle_plan
from phase2.src.conformal import ConformalPredictor
from phase2.src.foundation import write_json
from phase2.experiments.e05_conformal import P2,load_permitted_data
from phase2.experiments.e06_reliability import verify_previous,sha

OUT=P2/'results/acquisition'


def roles_from_e5(dev,seed):
    previous=json.loads((P2/'results/reliability/split.json').read_text())
    rng=np.random.default_rng(seed)
    pilot=[]
    for _,rows in dev.loc[previous['evaluation']].groupby('label',sort=True):
        pilot.append(int(rng.choice(rows.index.to_numpy())))
    roles={'threshold':previous['calibration'],'selection':sorted(set(previous['evaluation'])-set(pilot)),
           'pilot':pilot}
    if [len(v) for v in roles.values()]!=[121,99,22] or len(set(sum(roles.values(),[])))!=242:
        raise ValueError('Acquisition development roles must be disjoint')
    if set(sum(roles.values(),[]))!=set(dev.index): raise ValueError('Roles escaped development')
    return roles


def schedule(cfg,name):
    value=cfg['cost_schedules'][name]
    return CostSchedule(name,{FEATURES.index(k):v for k,v in value['individual'].items()},value['bundle'])


def initial_mask(name='weather'):
    mask=np.zeros(7,bool)
    mask[list(WEATHER)]=name in {'weather','weather_ph','full'}
    if name=='weather_ph': mask[5]=True
    if name=='full': mask[:]=True
    if name not in {'weather','weather_ph','full','none'}: raise ValueError('Unknown initial mask')
    return mask


def environment(dev,row_id,role,scenario,costs,budget,scales,seed,mask_name='weather'):
    reference=dev.loc[row_id,FEATURES].to_numpy(dtype=float).copy()
    reference[3]+=scenario['temperature_shift']
    return MeasurementEnvironment(reference,initial_mask(mask_name),costs,budget,
        stable_seed(seed,'physical',role,int(row_id),scenario),
        initial_variance=np.square(scales*scenario['initial_noise']),
        future_variance=np.square(scales*scenario['future_noise']))


def matrices_for_subsets(dev,ids,role,scenario,scales,seed):
    book=CostSchedule('calibration_only',{j:1 for j in SOIL})
    matrices=[]
    for subset in all_subsets():
        states=[]
        for row_id in ids:
            env=environment(dev,row_id,role,scenario,book,4,scales,seed)
            _,path=book.route(env.public_state().mask,subset)
            for action in path: env.purchase(action)
            states.append(env.public_state())
        matrices.append((np.array([s.values for s in states]),np.array([s.mask for s in states]),
                         np.array([s.observed_variance for s in states])))
    return matrices


def posterior(model_id,model,matrix):
    x,mask,v=matrix
    return model.predict_proba(x,mask,v if model_id=='M8_noise_aware' else None)


def cp_name(model,method,target,scenario):
    return f'{model}_{method}_{int(target*100)}_{scenario}'


def get_engine(models,model_id,method,target,scenario,penalty=23):
    name=cp_name(model_id,method,target,scenario)
    cp=ConformalPredictor.load(OUT/'provisional'/f'{name}.json')
    return AcquisitionEngine(models[model_id],cp,model_id,name,model_id=='M8_noise_aware',penalty)


def verify_inputs(models):
    classes,old=verify_previous(models)
    verification=json.loads((P2/'results/reliability/verification.json').read_text())
    if verification['tests_passed']!=79 or not verification['model_and_split_hashes_match_prompt05']:
        raise ValueError('Prompt 06 verification incomplete')
    previous=json.loads((P2/'results/conformal/verification.json').read_text())
    expected=[v for k,v in previous['source_hashes'].items() if k.endswith('fitted_models.joblib')][0]
    if sha(P2/'results/gaussian/fitted_models.joblib')!=expected: raise ValueError('Model parameters changed')
    for model_id in ['M4_GNB_marginal','M7_full_marginal','M8_noise_aware']:
        model=models[model_id]
        if not np.isfinite(model.means_).all() or not np.isfinite(model.covariances_).all():
            raise ValueError('Nonfinite fitted parameters')
        for cov in model.covariances_:
            if not np.allclose(cov,cov.T): raise ValueError('Asymmetric fitted covariance')
            np.linalg.cholesky(cov)
    if not np.array_equal(models['M7_full_marginal'].covariances_,models['M8_noise_aware'].covariances_):
        raise ValueError('M7/M8 fitted covariances differ')
    return classes,old


def prepare(cfg,dev,fit,models,roles,digest):
    OUT.mkdir(parents=True,exist_ok=True)
    registry_path=OUT/'experiment_registry.json'
    registry={'stage':'Prompt07 implementation and limited pilot','config':cfg,'roles':roles,
        'source_sha256':digest,'fitted_model_sha256':sha(P2/'results/gaussian/fitted_models.joblib'),
        'final_calibration_used':False,'locked_test_used':False,'development_previously_examined':True,
        'full_E6_E7_run':False,'primary':'M8 unscaled global, nominal 90%',
        'baseline_noise_model':'M4/M7 ignore assumed observation AND future variance in likelihood and sampling; M8 uses both',
        'oracle':'Privileged label and realized future measurements; isolated optimistic reference',
        'calibration':'121 original records, one balanced random soil-subset mask per row; no replicated-score pooling',
        'candidate_configuration_frozen_before_pilot':False}
    if registry_path.exists() and json.loads(registry_path.read_text())['config']!=cfg:
        raise ValueError('Predeclared acquisition configuration changed')
    write_json(registry_path,registry)
    write_json(OUT/'roles.json',roles)
    write_json(OUT/'resolved_config.json',cfg)
    scales=fit[FEATURES].std(ddof=1).to_numpy()
    write_json(OUT/'noise_scales.json',scales.tolist())
    records=[];choices={};confidence={};calibration_log=[]
    for scenario in cfg['pilot_scenarios']:
        spec=cfg['scenarios'][scenario]
        t=time.perf_counter()
        cal_ids=roles['threshold']
        # Every reachable mask appears 7 or 8 times, but every original row only once.
        assignment=np.arange(len(cal_ids))%16
        np.random.default_rng(stable_seed(cfg['seed'],'mixture',scenario)).shuffle(assignment)
        cal_matrices=matrices_for_subsets(dev,cal_ids,'threshold',spec,scales,cfg['seed'])
        cal_matrix=tuple(np.array([cal_matrices[assignment[i]][component][i] for i in range(len(cal_ids))])
                         for component in range(3))
        selected=matrices_for_subsets(dev,roles['selection'],'selection',spec,scales,cfg['seed'])
        calibration_log.append({'scenario':scenario,'row_ids':cal_ids,'mask_codes':assignment.tolist(),
            'mixture_rule':cfg['threshold_mixture'],'physical_values':clean_json(cal_matrix[0]),
            'masks':cal_matrix[1].tolist(),'assumed_variances':cal_matrix[2].tolist()})
        for model_id in cfg['models']:
            model=models[model_id]
            probs=[posterior(model_id,model,m) for m in selected]
            pc=posterior(model_id,model,cal_matrix)
            y=dev.loc[roles['selection'],'label'].to_numpy()
            # Confidence tuning is independent of threshold fitting and pilot labels.
            p0=probs[0];pred0=model.classes_[p0.argmax(1)]
            trials=[]
            for cutoff in cfg['confidence_candidates']:
                keep=p0.max(1)>=cutoff;support=int(keep.sum());correct=int((pred0[keep]==y[keep]).sum())
                trials.append({'cutoff':cutoff,'support':support,'correct':correct,
                    'accuracy':correct/support if support else None,
                    'eligible':support>=cfg['confidence_min_support'] and correct/support>=cfg['confidence_required_accuracy']})
            eligible=[r['cutoff'] for r in trials if r['eligible']]
            confidence[scenario+'|'+model_id]={'cutoff':min(eligible) if eligible else None,
                'trials':trials,'row_ids':roles['selection'],'condition':'weather_only',
                'interpretation':'development accuracy screen, not an individual correctness or conformal guarantee'}
            for target in [cfg['primary_target'],cfg['secondary_target']]:
                for method in cfg['methods']:
                    name=cp_name(model_id,method,target,scenario)
                    cp=ConformalPredictor(model.classes_,round(1-target,2),method=='mondrian',cfg['mondrian_min_support'])
                    cp.fit(pc,dev.loc[cal_ids,'label'],cal_matrix[1],provenance={
                        'row_ids':cal_ids,'mask_codes':assignment.tolist(),'scenario':scenario,
                        'model':model_id,'mixture':cfg['threshold_mixture'],'source_sha256':digest,
                        'stage':'development_provisional_intermediate_only'})
                    cp.save(OUT/'provisional'/f'{name}.json')
                    subset_scores=[]
                    for subset,p,matrix in zip(all_subsets(),probs,selected):
                        point=model.classes_[p.argmax(1)];sets=cp.predict_sets(p,matrix[1],classes=model.classes_)
                        codes=pd.Categorical(y,categories=model.classes_).codes
                        sizes=sets.sum(1)
                        subset_scores.append({'subset':list(subset),
                            'accuracy':accuracy_score(y,point),'macro_f1':f1_score(y,point,labels=model.classes_,average='macro',zero_division=0),
                            'coverage':float(sets[np.arange(len(y)),codes].mean()),
                            'mean_set_size':float(sizes.mean()),'empty_rate':float((sizes==0).mean()),
                            'guarded_loss':float(guarded_set_loss(sizes,len(model.classes_),cfg['empty_penalty']).mean())})
                    for cost_name,cost_spec in cfg['cost_schedules'].items():
                        book=schedule(cfg,cost_name)
                        for budget in cost_spec['budgets']:
                            feasible=[]
                            for result in subset_scores:
                                cost,path=book.route(initial_mask(),result['subset'])
                                row={'scenario':scenario,'model':model_id,'method':method,'target':target,
                                    'cost_schedule':cost_name,'budget':budget,**result,'cost':cost,
                                    'action_plan':list(path),'feasible':cost<=budget+1e-10,
                                    'selection_rows':len(y),'threshold_id':name}
                                records.append(row)
                                if row['feasible']: feasible.append(row)
                            best=min(feasible,key=lambda r:(-r['accuracy'],-r['macro_f1'],r['guarded_loss'],r['cost'],r['subset']))
                            key='|'.join(map(str,[scenario,model_id,method,target,cost_name,budget]))
                            choices[key]={'subset':best['subset'],'plan':best['action_plan'],
                                          'selection_accuracy':best['accuracy'],'cost':best['cost']}
        print(f'Prepared {scenario} thresholds and 16-subset development selection in {time.perf_counter()-t:.1f}s',flush=True)
    # Store list-valued CSV cells as JSON, not Python representations.
    table=pd.DataFrame(records)
    for col in ['subset','action_plan']: table[col]=table[col].map(json.dumps)
    table.to_csv(OUT/'static_all_16_subsets.csv',index=False)
    write_json(OUT/'static_choices.json',choices)
    write_json(OUT/'confidence_selection.json',confidence)
    write_json(OUT/'threshold_mixture_metadata.json',calibration_log)
    freeze={'status':'candidate_only_not_final_freeze','config':cfg,'roles':roles,
        'static_choices_sha256':sha(OUT/'static_choices.json'),
        'confidence_sha256':sha(OUT/'confidence_selection.json'),
        'threshold_hashes':{p.name:sha(p) for p in (OUT/'provisional').glob('*.json')},
        'model_sha256':registry['fitted_model_sha256'],
        'final_terminal_calibration':'Reserved for Prompt08 after terminal policies, budgets, stopping and scenarios are frozen',
        'no_final_thresholds_may_feed_back_into_policy':True}
    write_json(OUT/'candidate_freeze.json',freeze)
    registry['candidate_configuration_frozen_before_pilot']=True
    registry['provisional_threshold_artifacts']=len(freeze['threshold_hashes'])
    write_json(registry_path,registry)


def make_policy(name,engine,env,cfg,scenario,cost_name,budget,choices,confidence,true_label=None):
    state=env.public_state();book=schedule(cfg,cost_name)
    if name=='A9':
        if true_label is None: raise ValueError('Oracle harness requires its separate evaluation label')
        _,future=env.privileged_oracle_values()
        return OraclePolicy(engine,oracle_plan(engine,state,future,true_label,book))
    plan=()
    if name=='A0':
        price,path=book.route(state.mask,SOIL)
        plan=path if price<=budget+1e-10 else ()
    elif name=='A5':
        key='|'.join(map(str,[scenario,engine.model_id,'mondrian' if engine.cp.mondrian else 'global',1-engine.cp.alpha,cost_name,budget]))
        selected=choices[key]['subset']
        _,plan=book.route(state.mask,selected)
    cutoff=confidence[scenario+'|'+engine.model_id]['cutoff']
    rules=StopRules(cutoff,cfg['singleton_stop'],cfg['positive_utility_tolerance'])
    return OrdinaryPolicy(name,engine,cfg['monte_carlo_samples'],rules,tuple(cfg['fixed_order']),plan)


def run_one(dev,row_id,engine,policy_name,cfg,roles,scenario,cost_name,budget,scales,choices,confidence,
            role='pilot',mask_name='weather',physical_spec=None):
    spec=cfg['scenarios'][scenario] if physical_spec is None else physical_spec
    env=environment(dev,row_id,role,spec,schedule(cfg,cost_name),budget,scales,cfg['seed'],mask_name)
    # Label crosses only the explicitly isolated oracle boundary.
    oracle_label=dev.loc[row_id,'label'] if policy_name=='A9' else None
    policy=make_policy(policy_name,engine,env,cfg,scenario,cost_name,budget,choices,confidence,oracle_label)
    episode_seed=stable_seed(cfg['pilot_random_seed'],int(row_id),scenario,mask_name)
    meta={'row_id':int(row_id),'scenario':scenario,'model':engine.model_id,
          'method':'mondrian' if engine.cp.mondrian else 'global','target':round(1-engine.cp.alpha,2),
          'cost_schedule':cost_name,'budget':budget,'initial_mask_name':mask_name,'role':role,
          'physical_spec':spec,'source_record_role':'development'}
    trace=run_episode(env,policy,episode_seed,meta)
    return trace


def summary_row(trace,label):
    meta=trace['metadata'];covered=label in trace['terminal_set'];size=len(trace['terminal_set'])
    steps=[s for s in trace['steps'] if s['action'] is not None]
    return {**meta,'policy':trace['policy'],'episode_seed':trace['seed'],'true_label':label,
        'point_prediction':trace['terminal_prediction'],'correct':trace['terminal_prediction']==label,
        'covered':covered,'set_size':size,'empty':size==0,'singleton':size==1,
        'singleton_correct':size==1 and covered,'cost':trace['cost'],
        'purchased_measurements':trace['purchased_measurements'],'stop_reason':trace['stop_reason'],
        'decision_seconds':sum(s['decision_seconds'] for s in trace['steps']),
        'decisions':len(trace['steps']),'threshold_changes':sum(s.get('threshold_changed',False) for s in steps),
        'canonical_trace_sha256':hashlib.sha256(canonical_trace(trace).encode()).hexdigest(),
        'provisional_only':True,'privileged_reference':trace['privileged']}


def smoke(cfg,dev,models,roles,scales,choices,confidence):
    traces=[];rows=[];replay=[]
    engine=get_engine(models,cfg['primary_model'],'global',.9,'clean')
    # Every policy, plus all cost schedules, noisy inputs and initial-mask/budget edge cases.
    for scenario in cfg['pilot_scenarios']:
        engine=get_engine(models,cfg['primary_model'],'global',.9,scenario)
        for cost_name in cfg['cost_schedules']:
            budgets=cfg['cost_schedules'][cost_name]['budgets']
            for budget in [budgets[0],budgets[2],budgets[-1]]:
                for policy_name in cfg['pilot_comparators']:
                    row_id=roles['pilot'][0]
                    trace=run_one(dev,row_id,engine,policy_name,cfg,roles,scenario,cost_name,budget,scales,choices,confidence)
                    rows.append(summary_row(trace,dev.loc[row_id,'label']));traces.append(trace)
                    if scenario=='clean' and cost_name=='A' and budget==budgets[-1]:
                        other=run_one(dev,row_id,engine,policy_name,cfg,roles,scenario,cost_name,budget,scales,choices,confidence)
                        replay.append({'policy':policy_name,'same_seed_replay':canonical_trace(trace)==canonical_trace(other)})
    for mask_name in cfg['initial_mask_smoke']:
        for method in ['global','mondrian']:
            engine=get_engine(models,cfg['primary_model'],method,.9,'noisy')
            trace=run_one(dev,roles['pilot'][1],engine,'A8',cfg,roles,'noisy','C',8,scales,choices,confidence,mask_name=mask_name)
            traces.append(trace);rows.append(summary_row(trace,dev.loc[roles['pilot'][1],'label']))
    if not all(r['same_seed_replay'] for r in replay): raise AssertionError('Deterministic replay failed')
    write_json(OUT/'smoke_traces.json',traces)
    pd.DataFrame(rows).drop(columns=['physical_spec']).to_csv(OUT/'smoke_results.csv',index=False)
    write_json(OUT/'trace_replay.json',replay)
    write_json(OUT/'smoke_verification.json',{'status':'passed','episodes':len(rows),
        'policies':sorted(set(r['policy'] for r in rows)),'replays':len(replay),'labels_in_policy':False,
        'note':'Empty/singleton and unaffordable analytical cases additionally covered by unit tests'})
    print(f'Acquisition smoke passed: {len(rows)} episodes and {len(replay)} deterministic replays',flush=True)


def mc_pilot(cfg,dev,models,roles,scales):
    rows=[]
    for scenario in cfg['pilot_scenarios']:
        engine=get_engine(models,cfg['primary_model'],'global',.9,scenario)
        for row_id in roles['pilot'][:cfg['mc_pilot_records']]:
            env=environment(dev,row_id,'pilot',cfg['scenarios'][scenario],schedule(cfg,'B'),11,scales,cfg['seed'])
            state=env.public_state()
            for rep in cfg['mc_replicates']:
                seed=stable_seed(rep,int(row_id),'mc_sensitivity')
                by_count={};timings={}
                for count in cfg['mc_sensitivity']:
                    t=time.perf_counter();candidates=engine.candidates(state,count,seed);elapsed=time.perf_counter()-t
                    by_count[count]=candidates
                    timings[count]=elapsed
                for count,candidates in by_count.items():
                    for policy in ['A6','A8']:
                        best=pick_candidate(candidates,policy+'_utility')
                        reference=pick_candidate(by_count[256],policy+'_utility')
                        selected=best['action'] if best[policy+'_utility']>cfg['positive_utility_tolerance'] else 'STOP'
                        ref_selected=reference['action'] if reference[policy+'_utility']>cfg['positive_utility_tolerance'] else 'STOP'
                        for item in candidates:
                            ref=next(r for r in by_count[256] if r['action']==item['action'])
                            rows.append({'row_id':row_id,'scenario':scenario,'replicate':rep,'samples':count,
                                'policy':policy,'action':item['action'],'utility':item[policy+'_utility'],
                                'reference_utility_256':ref[policy+'_utility'],
                                'selected_action':selected,'reference_action_256':ref_selected,
                                'action_agreement_256':selected==ref_selected,
                                'candidate_batch_seconds':timings[count],'primary_n':cfg['monte_carlo_samples']})
    pd.DataFrame(rows).to_csv(OUT/'monte_carlo_sensitivity.csv',index=False)
    write_json(OUT/'mc_profile.json',{'status':'passed','states':2*cfg['mc_pilot_records'],
        'counts':cfg['mc_sensitivity'],'primary_count_retained':100,'rows':len(rows)})
    print(f'Monte Carlo pilot complete: {len(rows)} candidate utility measurements',flush=True)


def pilot(cfg,dev,models,roles,scales,choices,confidence):
    if json.loads((OUT/'smoke_verification.json').read_text())['status']!='passed': raise ValueError('Smoke verification required')
    if json.loads((OUT/'mc_profile.json').read_text())['status']!='passed': raise ValueError('MC runtime/correctness pilot required')
    if json.loads((OUT/'conditional_sampling_verification.json').read_text())['status']!='passed':
        raise ValueError('Analytical conditional sampler verification required before expansion')
    profiles=[]
    # A6/A8 share exactly the same engine, conditional sampler, draws, costs and stopping settings.
    variants=[(cfg['primary_model'],'global',.9,'primary')]
    variants += [(model,method,target,'sensitivity') for model in cfg['models'] for method in cfg['methods']
                 for target in [.9,.95] if (model,method,target)!=(cfg['primary_model'],'global',.9)]
    all_rows=[]
    with gzip.open(OUT/'pilot_traces.jsonl.gz','wt',encoding='utf-8') as handle:
        for model,method,target,kind in variants:
            for scenario in cfg['pilot_scenarios']:
                engine=get_engine(models,model,method,target,scenario)
                t=time.perf_counter();episodes=0
                cost_names=cfg['cost_schedules'] if kind=='primary' else [cfg['sensitivity_schedule']]
                policies=cfg['pilot_comparators'] if kind=='primary' else cfg['sensitivity_policies']
                for cost_name in cost_names:
                    budgets=cfg['cost_schedules'][cost_name]['budgets'] if kind=='primary' else [cfg['sensitivity_budget']]
                    for budget in budgets:
                        for row_id in roles['pilot']:
                            for name in policies:
                                trace=run_one(dev,row_id,engine,name,cfg,roles,scenario,cost_name,budget,scales,choices,confidence)
                                trace['metadata']['variant']=kind
                                handle.write(json.dumps(trace,allow_nan=False)+'\n')
                                row=summary_row(trace,dev.loc[row_id,'label']);row.pop('physical_spec')
                                all_rows.append(row);episodes+=1
                profiles.append({'model':model,'method':method,'target':target,'scenario':scenario,
                    'variant':kind,'episodes':episodes,'wall_seconds':time.perf_counter()-t,**engine.profile})
                print(f'Pilot {kind} {model} {method} {target} {scenario}: {episodes} episodes',flush=True)
    pd.DataFrame(all_rows).to_csv(OUT/'pilot_episode_evaluation.csv',index=False)
    pd.DataFrame(profiles).to_csv(OUT/'runtime_benchmarks.csv',index=False)
    extra=[]
    with gzip.open(OUT/'sensitivity_traces.jsonl.gz','wt',encoding='utf-8') as handle:
        for scenario in cfg['pilot_scenarios']:
            for method in ['global','mondrian']:
                for penalty in cfg['penalty_sensitivity']:
                    engine=get_engine(models,cfg['primary_model'],method,.9,scenario,penalty)
                    for row_id in roles['pilot'][:4]:
                        trace=run_one(dev,row_id,engine,'A8',cfg,roles,scenario,'B',7,scales,choices,confidence)
                        trace['metadata']['variant']='empty_penalty';trace['metadata']['empty_penalty']=penalty
                        handle.write(json.dumps(trace,allow_nan=False)+'\n')
                        row=summary_row(trace,dev.loc[row_id,'label']);row.pop('physical_spec');extra.append(row)
        for mask_name in ['none','weather_ph']:
            engine=get_engine(models,cfg['primary_model'],'global',.9,'noisy')
            for row_id in roles['pilot'][:4]:
                trace=run_one(dev,row_id,engine,'A8',cfg,roles,'noisy','B',7,scales,choices,confidence,
                    mask_name=mask_name,physical_spec=cfg['scenarios']['shifted_noisy'])
                trace['metadata']['variant']='shifted_initial_mask'
                handle.write(json.dumps(trace,allow_nan=False)+'\n')
                row=summary_row(trace,dev.loc[row_id,'label']);row.pop('physical_spec');extra.append(row)
    pd.DataFrame(extra).to_csv(OUT/'limited_sensitivities.csv',index=False)
    # Cold decision timing prevents shared-candidate caching from making A8 look
    # computationally cheaper simply because A6 was run first.
    cold=[]
    for scenario in cfg['pilot_scenarios']:
        for row_id in roles['pilot'][:4]:
            for name in ['A6','A7','A8']:
                engine=get_engine(models,cfg['primary_model'],'global',.9,scenario)
                env=environment(dev,row_id,'pilot',cfg['scenarios'][scenario],schedule(cfg,'B'),7,scales,cfg['seed'])
                policy=make_policy(name,engine,env,cfg,scenario,'B',7,choices,confidence)
                t=time.perf_counter();decision=policy.decide(env.public_state(),stable_seed(42,int(row_id),'cold'),0)
                cold.append({'row_id':row_id,'scenario':scenario,'policy':name,'cold_seconds':time.perf_counter()-t,
                    'action':decision['action'],'stop_reason':decision['stop_reason'],'candidate_cache_initially_empty':True})
    pd.DataFrame(cold).to_csv(OUT/'cold_decision_runtime.csv',index=False)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['prepare','smoke','mc','pilot','report'],required=True)
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    cfg=yaml.safe_load((P2/'configs/acquisition.yaml').read_text())
    fit,dev,parts,digest=load_permitted_data()
    models=joblib.load(P2/'results/gaussian/fitted_models.joblib')
    verify_inputs(models);models={k:models[k] for k in cfg['models']}
    roles=roles_from_e5(dev,cfg['seed'])
    if set(sum(roles.values(),[])) & set(parts['calibration']+parts['test']): raise ValueError('Forbidden row access')
    scales=fit[FEATURES].std(ddof=1).to_numpy()
    with threadpool_limits(limits=1):
        if args.stage=='prepare': prepare(cfg,dev,fit,models,roles,digest);return
        registry=json.loads((OUT/'experiment_registry.json').read_text())
        if registry['config']!=cfg or registry['roles']!=roles: raise ValueError('Candidate protocol changed')
        freeze=json.loads((OUT/'candidate_freeze.json').read_text())
        sources={str(p.relative_to(P2)):sha(p) for p in [P2/'src/acquisition.py',P2/'src/acquisition_oracle.py',
            P2/'src/gaussian.py',P2/'src/conformal.py']}
        if 'policy_source_hashes' in freeze and freeze['policy_source_hashes']!=sources:
            raise ValueError('Candidate policy code changed; rerun preparation and record the revision before pilot')
        if 'policy_source_hashes' not in freeze:
            freeze['policy_source_hashes']=sources
            write_json(OUT/'candidate_freeze.json',freeze)
        for name,expected in freeze['threshold_hashes'].items():
            if sha(OUT/'provisional'/name)!=expected: raise ValueError('Frozen provisional thresholds changed')
        if sha(OUT/'static_choices.json')!=freeze['static_choices_sha256'] or sha(OUT/'confidence_selection.json')!=freeze['confidence_sha256']:
            raise ValueError('Frozen policy selection changed')
        choices=json.loads((OUT/'static_choices.json').read_text());confidence=json.loads((OUT/'confidence_selection.json').read_text())
        if args.stage=='smoke': smoke(cfg,dev,models,roles,scales,choices,confidence)
        elif args.stage=='mc': mc_pilot(cfg,dev,models,roles,scales)
        elif args.stage=='pilot': pilot(cfg,dev,models,roles,scales,choices,confidence)
        else:
            from phase2.experiments.e07_report import report
            report(OUT,cfg)


if __name__=='__main__': main()
