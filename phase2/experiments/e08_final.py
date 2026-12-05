"""Freeze -> independent calibration -> locked evaluation -> measured reporting.

No reserved records can be parsed before the source/input freeze is verified.
"""
import argparse
import gzip
import importlib.metadata
import json
import platform
import subprocess
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score,f1_score
from threadpoolctl import threadpool_limits

from phase2.src.acquisition import (OrdinaryPolicy,StopRules,run_episode,canonical_trace,stable_seed,SOIL)
from phase2.src.acquisition_oracle import OraclePolicy,oracle_plan
from phase2.src.conformal import ConformalPredictor,reliability_metrics
from phase2.src.corruption import FEATURES,fit_feature_statistics,fit_noise_scales
from phase2.src.foundation import write_json
from phase2.src.final_evaluation import (CachedAcquisitionEngine,digest,append_access,verify_freeze,load_reserved,compact_episode)
from phase2.experiments import e07_acquisition as a7
from phase2.experiments.e05_conformal import P2,load_permitted_data
from phase2.experiments.e04_robustness import _build_scenario_stream,_predict_proba
from phase2.experiments.e06_reliability import protocol as reliability_protocol,seed_inputs

ROOT=P2.parent;OUT=P2/'results/final';MANIFEST=OUT/'freeze_manifest.json';LOG=OUT/'access_log.jsonl'


def config(): return yaml.safe_load((P2/'configs/final.yaml').read_text())


def engine(models,model,method,scenario,cached=True,oracle_only=False):
    cp=ConformalPredictor.load(a7.OUT/'provisional'/f'{a7.cp_name(model,method,.9,scenario)}.json')
    cls=CachedAcquisitionEngine if cached else a7.AcquisitionEngine
    result=cls(models[model],cp,model,a7.cp_name(model,method,.9,scenario),model=='M8_noise_aware',23)
    result.oracle_only=oracle_only
    return result


def cases(cfg,seed,scenario):
    result=[]
    for budget in cfg['primary_budgets']:
        for policy in cfg['primary_policies']:
            result.append(dict(family='E6',model='M8_noise_aware',method='global',cost_schedule='B',budget=budget,policy=policy))
    for variant in cfg['ablation_variants']:
        model,method=variant.split('_')
        model={'M4':'M4_GNB_marginal','M7':'M7_full_marginal','M8':'M8_noise_aware'}[model]
        result.append(dict(family='E7',model=model,method=method,cost_schedule='B',budget=cfg['ablation_budget'],policy='A8'))
    if seed in cfg['cost_sensitivity_seeds'] and scenario in cfg['secondary_cost_conditions']:
        for cost,budgets in cfg['secondary_costs'].items():
            for budget in budgets:
                for policy in cfg['secondary_cost_policies']:
                    result.append(dict(family='E6_cost_sensitivity',model='M8_noise_aware',method='global',
                                       cost_schedule=cost,budget=budget,policy=policy))
    for r in result: r['case_id']='|'.join(str(r[k]) for k in ['family','model','method','cost_schedule','budget','policy'])
    return result


def execute_episode(frame,row_id,role,scenario,seed,case,eng,book,cfg7,scales,choices,oracle_label=None):
    cfg7={**cfg7,'seed':stable_seed(cfg7['seed'],'final',seed),'pilot_random_seed':seed}
    env=a7.environment(frame,row_id,role,cfg7['scenarios'][scenario],book,case['budget'],scales,cfg7['seed'])
    state=env.public_state();name=case['policy'];plan=()
    if (name=='A9')!=bool(getattr(eng,'oracle_only',False)):
        raise ValueError('Oracle and ordinary observation caches must be isolated')
    if name=='A0':
        cost,path=book.route(state.mask,SOIL);plan=path if cost<=case['budget']+1e-10 else ()
    if name=='A5':
        key='|'.join(map(str,[scenario,case['model'],case['method'],.9,case['cost_schedule'],case['budget']]))
        _,plan=book.route(state.mask,choices[key]['subset'])
    if name=='A9':
        if oracle_label is None: raise ValueError('Privileged oracle label must be explicit')
        _,future=env.privileged_oracle_values()
        policy=OraclePolicy(eng,oracle_plan(eng,state,future,oracle_label,book))
    else:
        policy=OrdinaryPolicy(name,eng,100,StopRules(.8,False,1e-12),tuple(cfg7['fixed_order']),plan)
    stream=stable_seed(seed,int(row_id),scenario,'weather')
    return run_episode(env,policy,stream,{'row_id':int(row_id),'scenario':scenario,'role':role,
        'model':case['model'],'method':case['method'],'cost_schedule':case['cost_schedule'],
        'budget':case['budget'],'family':case['family'],'case_id':case['case_id']})


def preflight():
    OUT.mkdir(parents=True,exist_ok=True)
    fit,dev,parts,source=load_permitted_data();models=joblib.load(P2/'results/gaussian/fitted_models.joblib')
    a7.verify_inputs(models)
    cfg=config();cfg7=yaml.safe_load((P2/'configs/acquisition.yaml').read_text())
    choices=json.loads((a7.OUT/'static_choices.json').read_text());scales=fit[FEATURES].std(ddof=1).to_numpy()
    pilot=json.loads((a7.OUT/'roles.json').read_text())['pilot']
    parity=[];profiles=[];t=time.perf_counter()
    for scenario in cfg['acquisition_conditions']:
        fast=engine(models,'M8_noise_aware','global',scenario)
        slow=engine(models,'M8_noise_aware','global',scenario,False)
        oracle_fast=engine(models,'M8_noise_aware','global',scenario,oracle_only=True)
        oracle_slow=engine(models,'M8_noise_aware','global',scenario,False,True)
        book=a7.schedule(cfg7,'B')
        for name in cfg['primary_policies']:
            case=dict(family='development_rehearsal',model='M8_noise_aware',method='global',cost_schedule='B',budget=7,policy=name,case_id='rehearsal')
            label=dev.loc[pilot[0],'label'] if name=='A9' else None
            a=execute_episode(dev,pilot[0],'development_rehearsal',scenario,42,case,oracle_fast if name=='A9' else fast,book,cfg7,scales,choices,label)
            b=execute_episode(dev,pilot[0],'development_rehearsal',scenario,42,case,oracle_slow if name=='A9' else slow,book,cfg7,scales,choices,label)
            if canonical_trace(a)!=canonical_trace(b): raise AssertionError('Optimized acquisition changed '+name)
            parity.append({'scenario':scenario,'policy':name,'exact_trace_parity':True})
        start=time.perf_counter();count=0
        for budget in [0,7,11]:
            for row in pilot:
                for name in cfg['primary_policies']:
                    case=dict(family='development_profile',model='M8_noise_aware',method='global',cost_schedule='B',budget=budget,policy=name,case_id='profile')
                    label=dev.loc[row,'label'] if name=='A9' else None
                    execute_episode(dev,row,'development_profile',scenario,42,case,oracle_fast if name=='A9' else fast,book,cfg7,scales,choices,label);count+=1
        profiles.append({'scenario':scenario,'episodes':count,'seconds':time.perf_counter()-start})
    # End-to-end terminal calibration rehearsal, exclusively on development IDs.
    roles=json.loads((a7.OUT/'roles.json').read_text());rehearsals=[]
    for scenario in cfg['acquisition_conditions']:
        eng=engine(models,'M8_noise_aware','global',scenario);book=a7.schedule(cfg7,'B')
        case=dict(family='rehearsal',model='M8_noise_aware',method='global',cost_schedule='B',budget=7,policy='A8',case_id='rehearsal_A8')
        values={}
        for role,ids in [('calibration',roles['threshold']),('evaluation',roles['pilot'])]:
            traces=[execute_episode(dev,row,'rehearsal_'+role,scenario,42,case,eng,book,cfg7,scales,choices) for row in ids]
            values[role]=(np.array([v['terminal_probabilities'] for v in traces]),np.array([v['terminal_mask'] for v in traces]))
        cp=ConformalPredictor(eng.model.classes_,.05)
        cp.fit(values['calibration'][0],dev.loc[roles['threshold'],'label'],values['calibration'][1])
        sets=cp.predict_sets(*values['evaluation'],classes=eng.model.classes_)
        rehearse=reliability_metrics(values['evaluation'][0],dev.loc[roles['pilot'],'label'],sets,eng.model.classes_,values['evaluation'][1],.95)
        rehearsals.append({'scenario':scenario,'calibration_rows':121,'evaluation_rows':22,'coverage':rehearse['coverage'],'status':'passed'})
    observed=pd.read_csv(a7.OUT/'pilot_episode_evaluation.csv')
    cell=observed[(observed.variant=='primary')&(observed.scenario=='noisy')&(observed.cost_schedule=='B')&(observed.budget==7)]
    audit=[]
    for policy,rows in cell.groupby('policy'):
        audit.append({'policy':policy,'episodes':len(rows),'correct':int(rows.correct.sum()),'covered':int(rows.covered.sum()),
            'zero_cost':int((rows.cost==0).sum()),'total_cost':float(rows.cost.sum()),'purchased':int(rows.purchased_measurements.sum()),
            'stop_reasons':rows.stop_reason.value_counts().to_dict()})
    write_json(OUT/'near_zero_cost_development_audit.json',audit)
    total_episodes=sum(len(cases(cfg,s,cond))*968 for s in cfg['acquisition_seeds'] for cond in cfg['acquisition_conditions'])
    mean=sum(p['seconds'] for p in profiles)/sum(p['episodes'] for p in profiles)
    record={'status':'passed','trace_parity':parity,'terminal_calibration_rehearsal':rehearsals,
        'development_profiles':profiles,'projected_final_acquisition_episodes':total_episodes,
        'estimated_acquisition_seconds':mean*total_episodes,'source_sha256':source,
        'reserved_rows_accessed':False,'seconds':time.perf_counter()-t}
    write_json(OUT/'preflight.json',record);print(json.dumps(record,indent=2),flush=True)


def frozen_hashes():
    files=[]
    for folder in ['src','experiments','tests','configs']:
        files.extend((P2/folder).glob('*.py' if folder!='configs' else '*.yaml'))
    files += [P2/'data/Crop_recommendation.csv',P2/'data/splits/foundation.json',
        P2/'results/gaussian/fitted_models.joblib',P2/'results/gaussian/model_config.json',
        a7.OUT/'candidate_freeze.json',a7.OUT/'static_choices.json',a7.OUT/'confidence_selection.json',
        ROOT/'requirements.txt',P2/'requirements.txt']
    files += list((a7.OUT/'provisional').glob('*.json'))
    return {str(p.relative_to(ROOT)):digest(p) for p in sorted(set(files))}


def freeze():
    if MANIFEST.exists(): verify_freeze(MANIFEST,ROOT);print('Existing immutable freeze verified');return
    pre=json.loads((OUT/'preflight.json').read_text())
    if pre['status']!='passed': raise ValueError('Development preflight must pass')
    import xml.etree.ElementTree as ET
    tests=ET.parse(OUT/'preflight_tests.xml').find('.//testsuite')
    if int(tests.attrib['failures']) or int(tests.attrib['errors']) or int(tests.attrib['tests'])<114:
        raise ValueError('All regression tests must pass before freezing')
    cfg=config();parts=json.loads((P2/'data/splits/foundation.json').read_text())['partitions']
    try: revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    except Exception: revision='unavailable_source_hashes_authoritative'
    record={'status':'frozen','config':cfg,'partitions':parts,'hashes':frozen_hashes(),
        'git_revision':revision,'dirty_sources_included_by_hash':True,'preflight':pre,
        'packages':{name:importlib.metadata.version(name) for name in ['numpy','scipy','pandas','scikit-learn','joblib','matplotlib']},
        'platform':platform.platform(),'tests':tests.attrib,
        'policy_definition':'Frozen Prompt07 M8 global provisional 90%, 100 MC, empty penalty23, confidence .8, no explicit singleton stop; no-positive-utility remains',
        'terminal_definition':'Independent final terminal calibration on 528 original rows per frozen condition/seed/policy/budget. Never feeds back into policy.',
        'analysis':'Paired original-test-record cluster bootstrap with all seeds together, 1000 draws, conditional fitted thresholds; Holm within contrast family.',
        'assumptions':'Previously inspected Phase1 test; fixed class quotas; synthetic label-preserving corruptions; no field/individual/arbitrary-shift guarantee.',
        'oracle':'A9 privileged separate optimistic reference; not deployable and no ordinary conformal guarantee claimed'}
    write_json(MANIFEST,record);MANIFEST.with_suffix('.sha256').write_text(digest(MANIFEST))
    append_access(LOG,'freeze_created',freeze_sha256=digest(MANIFEST),test_accesses=0)
    verify_freeze(MANIFEST,ROOT);print('Freeze saved and verified; reserved data still unopened',flush=True)


def reliability_and_robustness(cfg,models,cal,test,fit):
    directory=OUT/'classification_reliability';directory.mkdir(exist_ok=True)
    stats=fit_feature_statistics(fit[FEATURES]);scales=fit_noise_scales(fit[FEATURES])
    r4=yaml.safe_load((P2/'configs/robustness.yaml').read_text());r5=yaml.safe_load((P2/'configs/reliability.yaml').read_text())
    classes=list(models['M8_noise_aware'].classes_)
    for seed in cfg['classification_seeds']:
        done=directory/f'seed{seed}_complete.json'
        if done.exists(): continue
        append_access(LOG,'test_prediction_start',experiment='E1_E5',seed=seed,records=len(test),freeze_sha256=digest(MANIFEST))
        start=time.perf_counter();metrics=[];outcomes=[]
        x=test[FEATURES].reset_index(drop=True);y=test.label.to_numpy()
        for experiment,scenario,result in _build_scenario_stream(seed,fit[FEATURES],x,test.index.tolist(),r4,stats,scales):
            for name,model in models.items():
                p=_predict_proba(name,model,result);pred=model.classes_[p.argmax(1)]
                metrics.append({'experiment':experiment,'scenario':scenario,'seed':seed,'model':name,
                    'accuracy':accuracy_score(y,pred),'macro_f1':f1_score(y,pred,labels=classes,average='macro',zero_division=0),
                    'count':len(y)})
                outcomes.append(pd.DataFrame({'row_id':test.index,'seed':seed,'scenario':scenario,'experiment':experiment,
                    'model':name,'true_label':y,'point_prediction':pred,'correct':pred==y}))
        pd.DataFrame(metrics).to_csv(directory/f'classification_metrics_seed{seed}.csv',index=False)
        pd.concat(outcomes,ignore_index=True).to_csv(directory/f'classification_rows_seed{seed}.csv.gz',index=False,compression='gzip')
        # Independent calibration/evaluation corruption streams on reserved rows.
        combined=pd.concat([cal,test]);split={'calibration':cal.index.tolist(),'evaluation':test.index.tolist()}
        inputs=seed_inputs(combined,split,r5,seed,stats,scales)
        probs={};fitted_thresholds={}
        conditions=reliability_protocol(r5)
        required_calibration={condition['calibration'] for condition in conditions}
        for (role,condition),result in inputs.items():
            if role!='calibration' or condition not in required_calibration: continue
            for name in ['M4_GNB_marginal','M7_full_marginal','M8_noise_aware']:
                probs[(role,condition,name)]=_predict_proba(name,models[name],result)
                for target in cfg['reliability_targets']:
                    for method in ['global','mondrian']:
                        cp=ConformalPredictor(classes,round(1-target,2),method=='mondrian',20,'final')
                        cp.fit(probs[(role,condition,name)],cal.label.to_numpy(),result.observation_mask.to_numpy(),
                            partition='final_calibration',provenance={'freeze':digest(MANIFEST),
                                'row_ids':cal.index.tolist(),'condition':condition,'seed':seed,'model':name})
                        fitted_thresholds[(condition,name,target,method)]=cp
                        cp.save(directory/'final'/f'{seed}_{condition}_{name}_{method}_{int(target*100)}.json')
        append_access(LOG,'reliability_thresholds_calibrated',seed=seed,thresholds=len(fitted_thresholds))
        for (role,condition),result in inputs.items():
            if role!='evaluation': continue
            for name in ['M4_GNB_marginal','M7_full_marginal','M8_noise_aware']:
                probs[(role,condition,name)]=_predict_proba(name,models[name],result)
        rows=[];reliability=[];thresholds=[]
        for condition in conditions:
            a,b=condition['calibration'],condition['evaluation']
            cm=inputs[('calibration',a)].observation_mask.to_numpy();tm=inputs[('evaluation',b)].observation_mask.to_numpy()
            for name in ['M4_GNB_marginal','M7_full_marginal','M8_noise_aware']:
                pc=probs[('calibration',a,name)];pt=probs[('evaluation',b,name)]
                for target in cfg['reliability_targets']:
                    for method in ['global','mondrian']:
                        cp=fitted_thresholds[(a,name,target,method)]
                        sets=cp.predict_sets(pt,tm,classes=classes);sizes=sets.sum(1)
                        codes=pd.Categorical(test.label,categories=classes).codes
                        covered=sets[np.arange(len(test)),codes];pred=np.asarray(classes)[pt.argmax(1)]
                        common={'seed':seed,'scenario':condition['scenario'],'matched':condition['matched'],
                                'model':name,'method':method,'target':target}
                        metric=reliability_metrics(pt,test.label.to_numpy(),sets,classes,tm,target)
                        reliability.append({**common,**metric})
                        rows.append(pd.DataFrame({**common,'row_id':test.index,'true_label':test.label.to_numpy(),
                            'point_prediction':pred,'correct':pred==test.label.to_numpy(),'covered':covered,'set_size':sizes,
                            'empty':sizes==0,'singleton':sizes==1,'singleton_correct':(sizes==1)&covered,
                            'full':sizes==22,'observed_count':tm.sum(1),
                            'set_bits':(sets*np.left_shift(np.uint32(1),np.arange(22,dtype=np.uint32))).sum(1)}))
        write_json(directory/f'reliability_metrics_seed{seed}.json',reliability)
        pd.concat(rows,ignore_index=True).to_csv(directory/f'reliability_rows_seed{seed}.csv.gz',index=False,compression='gzip')
        write_json(done,{'status':'complete','classification_metrics':len(metrics),'reliability_metrics':len(reliability),
                         'seconds':time.perf_counter()-start,'freeze_sha256':digest(MANIFEST)})
        append_access(LOG,'test_prediction_complete',experiment='E1_E5',seed=seed)
        print(f'Final E1-E5 seed {seed} complete ({time.perf_counter()-start:.1f}s)',flush=True)


def acquisition(cfg,models,cal,test,fit):
    directory=OUT/'acquisition';directory.mkdir(exist_ok=True)
    cfg7=yaml.safe_load((P2/'configs/acquisition.yaml').read_text())
    choices=json.loads((a7.OUT/'static_choices.json').read_text());scales=fit[FEATURES].std(ddof=1).to_numpy()
    classes=list(models['M8_noise_aware'].classes_)
    for seed in cfg['acquisition_seeds']:
        for scenario in cfg['acquisition_conditions']:
            marker=directory/f'{seed}_{scenario}_complete.json'
            if marker.exists(): continue
            start=time.perf_counter();planned=cases(cfg,seed,scenario)
            by_role={};representatives=[]
            for role,frame in [('calibration',cal),('test',test)]:
                append_access(LOG,'terminal_prediction_start',partition=role,seed=seed,scenario=scenario,cases=len(planned),
                              freeze_sha256=digest(MANIFEST))
                engines={};books={name:a7.schedule(cfg7,name) for name in cfg7['cost_schedules']};records=[]
                for i,row_id in enumerate(frame.index):
                    for case in planned:
                        key=(case['model'],case['method'],case['policy']=='A9')
                        if key not in engines:
                            engines[key]=engine(models,case['model'],case['method'],scenario,oracle_only=key[2])
                        label=frame.loc[row_id,'label'] if case['policy']=='A9' else None
                        trace=execute_episode(frame,row_id,role,scenario,seed,case,engines[key],books[case['cost_schedule']],cfg7,scales,choices,label)
                        record={**case,'scenario':scenario,'seed':seed,'role':role,
                                **compact_episode(trace,frame.loc[row_id,'label'])}
                        records.append(record)
                        if role=='test' and i<2: representatives.append(trace)
                    if (i+1)%110==0: print(f'E6/E7 seed {seed} {scenario} {role}: {i+1}/{len(frame)} records',flush=True)
                by_role[role]=records
                with gzip.open(directory/f'{seed}_{scenario}_{role}_terminals.jsonl.gz','wt',encoding='utf-8') as f:
                    for r in records: f.write(json.dumps(r,allow_nan=False)+'\n')
                append_access(LOG,'terminal_prediction_complete',partition=role,seed=seed,scenario=scenario,episodes=len(records))
                # Final thresholds are created before test terminal predictions.
                if role=='calibration':
                    cps={}
                    for case in planned:
                        values=[r for r in records if r['case_id']==case['case_id']]
                        p=np.array([r['probabilities'] for r in values]);mask=np.array([r['mask'] for r in values])
                        for target in cfg['terminal_targets']:
                            for method in cfg['terminal_methods']:
                                cp=ConformalPredictor(classes,round(1-target,2),method=='mondrian',20,'final')
                                cp.fit(p,[r['true_label'] for r in values],mask,partition='final_calibration',provenance={
                                    'row_ids':cal.index.tolist(),'case_id':case['case_id'],'seed':seed,'condition':scenario,
                                    'freeze_sha256':digest(MANIFEST),'terminal_procedure':True,'privileged':case['policy']=='A9'})
                                cps[(case['case_id'],target,method)]=cp
                                filename=case['case_id'].replace('|','_')+f'_{seed}_{scenario}_{target}_{method}.json'
                                cp.save(directory/'final'/filename)
            evaluation=[];metrics=[]
            for case in planned:
                values=[r for r in by_role['test'] if r['case_id']==case['case_id']]
                p=np.array([r['probabilities'] for r in values]);mask=np.array([r['mask'] for r in values])
                labels=[r['true_label'] for r in values];codes=pd.Categorical(labels,categories=classes).codes
                for target in cfg['terminal_targets']:
                    for method in cfg['terminal_methods']:
                        cp=cps[(case['case_id'],target,method)];sets=cp.predict_sets(p,mask,classes=classes);sizes=sets.sum(1)
                        common={**case,'scenario':scenario,'seed':seed,'target':target,'terminal_method':method}
                        metric=reliability_metrics(p,labels,sets,classes,mask,target)
                        point=np.asarray(classes)[p.argmax(1)]
                        metrics.append({**common,**metric,'accuracy':accuracy_score(labels,point),
                            'macro_f1':f1_score(labels,point,labels=classes,average='macro',zero_division=0),
                            'mean_cost':float(np.mean([r['cost'] for r in values]))})
                        base=pd.DataFrame([{k:v for k,v in r.items() if k not in ['probabilities','mask','action_sequence','role']} for r in values])
                        for k,v in common.items(): base[k]=v
                        base['covered']=sets[np.arange(len(values)),codes];base['set_size']=sizes
                        base['empty']=sizes==0;base['singleton']=sizes==1;base['singleton_correct']=(sizes==1)&base.covered.to_numpy()
                        base['full']=sizes==22;base['correct']=point==np.asarray(labels)
                        base['set_bits']=(sets*np.left_shift(np.uint32(1),np.arange(22,dtype=np.uint32))).sum(1)
                        evaluation.append(base)
            write_json(directory/f'{seed}_{scenario}_metrics.json',metrics)
            pd.concat(evaluation,ignore_index=True).to_csv(directory/f'{seed}_{scenario}_rows.csv.gz',index=False,compression='gzip')
            with gzip.open(directory/f'{seed}_{scenario}_representative_traces.json.gz','wt',encoding='utf-8') as f:
                json.dump(representatives,f,allow_nan=False)
            write_json(marker,{'status':'complete','cases':len(planned),'seconds':time.perf_counter()-start,
                'calibration_episodes':len(by_role['calibration']),'test_episodes':len(by_role['test']),
                'metrics':len(metrics),'freeze_sha256':digest(MANIFEST)})
            print(f'Final E6/E7 {seed} {scenario} complete ({time.perf_counter()-start:.1f}s)',flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['preflight','freeze','run','analyze'],required=True)
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        if args.stage=='preflight': preflight();return
        if args.stage=='freeze': freeze();return
        cfg=verify_freeze(MANIFEST,ROOT)['config']
        if args.stage=='analyze':
            from phase2.experiments.e08_report import report
            report(OUT,cfg);return
        fit,_,_,_=load_permitted_data();models=joblib.load(P2/'results/gaussian/fitted_models.joblib')
        cal=load_reserved(ROOT,MANIFEST,'calibration',LOG)
        test=load_reserved(ROOT,MANIFEST,'test',LOG)
        reliability_and_robustness(cfg,models,cal,test,fit)
        acquisition(cfg,models,cal,test,fit)
        append_access(LOG,'all_frozen_predictions_complete',freeze_sha256=digest(MANIFEST))


if __name__=='__main__': main()
