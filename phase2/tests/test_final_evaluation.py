import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from phase2.src.final_evaluation import (CachedAcquisitionEngine,verify_freeze,load_reserved,digest,
                                         append_access,pareto_frontier)
from phase2.src.acquisition import (PublicState,CostSchedule,MeasurementEnvironment,OrdinaryPolicy,
                                    StopRules,run_episode,canonical_trace,SOIL,FEATURES)
from phase2.src.conformal import ConformalPredictor
from phase2.tests.test_acquisition import engine_fixture,state_fixture
from phase2.experiments import e08_final as e


def synthetic_freeze(root):
    source=root/'phase2/data/Crop_recommendation.csv';source.parent.mkdir(parents=True)
    frame=pd.DataFrame(np.arange(35).reshape(5,7),columns=FEATURES);frame['label']=['a','b','a','b','a']
    frame.to_csv(source,index=False)
    code=root/'implementation.py';code.write_text('frozen synthetic implementation')
    manifest=root/'freeze.json'
    manifest.write_text(json.dumps({'status':'frozen','hashes':{str(source.relative_to(root)):digest(source),
        'implementation.py':digest(code)},'partitions':{'calibration':[3,1],'test':[4,0]}}))
    manifest.with_suffix('.sha256').write_text(digest(manifest))
    return manifest


def test_reserved_access_requires_unchanged_source_freeze(tmp_path):
    with pytest.raises(ValueError): verify_freeze(tmp_path/'missing.json',tmp_path)
    manifest=synthetic_freeze(tmp_path)
    assert verify_freeze(manifest,tmp_path)['status']=='frozen'
    (tmp_path/'implementation.py').write_text('changed')
    with pytest.raises(ValueError,match='Frozen input'): verify_freeze(manifest,tmp_path)


def test_manifest_integrity_and_status_checks(tmp_path):
    manifest=synthetic_freeze(tmp_path)
    value=json.loads(manifest.read_text());value['status']='candidate'
    manifest.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='manifest changed'): verify_freeze(manifest,tmp_path)
    manifest.with_suffix('.sha256').write_text(digest(manifest))
    with pytest.raises(ValueError,match='not frozen'): verify_freeze(manifest,tmp_path)


def test_partition_loader_reads_only_declared_synthetic_rows_and_logs(tmp_path,monkeypatch):
    manifest=synthetic_freeze(tmp_path);log=tmp_path/'access.jsonl'
    from phase2.src import final_evaluation as f
    original=f.pd.read_csv;calls=[]
    def guarded(source,**kw):
        skip=kw['skiprows'];assert skip(3) and skip(2) and skip(4)
        calls.append(True)
        return original(source,**kw)
    monkeypatch.setattr(f.pd,'read_csv',guarded)
    frame=load_reserved(tmp_path,manifest,'test',log)
    assert frame.index.tolist()==[4,0] and frame.N.tolist()==[28,0]
    events=[json.loads(line) for line in log.read_text().splitlines()]
    assert [r['event'] for r in events]==['reserved_read_start','reserved_read_complete']
    assert calls and all(r['partition']=='test' for r in events)
    with pytest.raises(ValueError): load_reserved(tmp_path,manifest,'fit',log)


@pytest.mark.parametrize('budget',[0,1,4,7,11])
def test_pure_caches_preserve_affordable_candidates_and_trace(budget):
    base=engine_fixture()
    cached=CachedAcquisitionEngine(base.model,base.cp,base.model_id,base.threshold_id)
    book=CostSchedule('B',{0:4,1:3,2:3,5:1})
    mask=np.zeros(7,bool);mask[[3,4,6]]=True
    def env(): return MeasurementEnvironment(np.arange(7.),mask,book,budget,42,initial_variance=np.ones(7)*.1)
    a=run_episode(env(),OrdinaryPolicy('A8',base,32,StopRules()),42)
    b=run_episode(env(),OrdinaryPolicy('A8',cached,32,StopRules()),42)
    assert canonical_trace(a)==canonical_trace(b)


def test_terminal_final_threshold_cannot_feed_acquisition():
    base=engine_fixture();state=state_fixture(count=3)
    before=base.candidates(state,32,42)
    final=ConformalPredictor(base.model.classes_,.05,stage='final')
    final.fit([[.1,.9]]*30,['a']*30,partition='final_calibration')
    final.predict_sets([[.8,.2]],np.ones((1,7),bool))
    after=base.candidates(state,32,42)
    assert before==after
    with pytest.raises(ValueError): CachedAcquisitionEngine(base.model,final,'x','final_not_allowed')


def test_final_episode_does_not_read_ordinary_labels(monkeypatch):
    frame=pd.DataFrame([np.arange(7.)],columns=FEATURES);frame['label']=['a']
    original=frame._get_value
    def guarded(index,col,*args,**kwargs):
        if col=='label': raise AssertionError('label leak')
        return original(index,col,*args,**kwargs)
    monkeypatch.setattr(frame,'_get_value',guarded)
    cfg7={'seed':202607,'scenarios':{'clean':{'initial_noise':0.,'future_noise':0.,'temperature_shift':0.}},
          'fixed_order':['N','P','K','ph']}
    case=dict(policy='A8',model='fixture',method='global',cost_schedule='B',budget=7,family='synthetic',case_id='x')
    trace=e.execute_episode(frame,0,'synthetic_development','clean',42,case,engine_fixture(),
        CostSchedule('B',{0:4,1:3,2:3,5:1}),cfg7,np.ones(7),{})
    assert trace['metadata']['role']=='synthetic_development'
    case['policy']='A9'
    with pytest.raises(ValueError,match='isolated'):
        e.execute_episode(frame,0,'synthetic_development','clean',42,case,engine_fixture(),
            CostSchedule('B',{0:4,1:3,2:3,5:1}),cfg7,np.ones(7),{},oracle_label='a')


def test_oracle_future_values_do_not_populate_ordinary_state_cache():
    from phase2.src.acquisition_oracle import oracle_plan
    base=engine_fixture()
    ordinary=CachedAcquisitionEngine(base.model,base.cp,'fixture','provisional')
    privileged=CachedAcquisitionEngine(base.model,base.cp,'fixture','provisional')
    state=state_fixture(count=3);book=CostSchedule('B',{0:4,1:3,2:3,5:1})
    oracle_plan(privileged,state,np.arange(7.),'a',book)
    assert privileged.state_cache and not ordinary.state_cache


def test_case_grid_has_real_full_budget_and_required_ablations():
    cfg=e.config();grid=e.cases(cfg,42,'noisy')
    assert len(grid)==77 and len({r['case_id'] for r in grid})==77
    assert set(r['policy'] for r in grid if r['family']=='E6')=={f'A{i}' for i in range(10)}
    assert any(r['policy']=='A0' and r['budget']==11 for r in grid)
    assert {(r['model'],r['method']) for r in grid if r['family']=='E7'}=={
        ('M4_GNB_marginal','global'),('M7_full_marginal','global'),('M8_noise_aware','mondrian')}


def test_pareto_frontier_retains_ties_and_rejects_dominated_cost():
    frame=pd.DataFrame({'mean_cost':[0,1,2,1],'accuracy':[.8,.9,.85,.9]})
    assert pareto_frontier(frame,'accuracy').index.tolist()==[0,1,3]


def test_table_A_uses_declared_adapters_and_averaging_grid():
    from phase2.experiments.e08_report import table_a,MODELS
    rows=[]
    for model in MODELS:
        for experiment,scenario,f1 in [('E2_missingness','MCAR_m00',1),('E2_missingness','MCAR_m10',.5),
            ('E2_missingness','S8_no_measurements',0),('E3_noise','noise_n05_matched',.8),('E3_noise','noise_n05_zero',.2)]:
            rows.append(dict(model=model,experiment=experiment,scenario=scenario,macro_f1=f1,seed=42))
    table=table_a(pd.DataFrame(rows))
    assert (table.clean_f1==1).all() and (table.missing_input_f1==.25).all() and (table.noisy_input_f1==.8).all()
    assert table.iloc[0].missing_adapter=='fitting-only median imputation'


def test_final_binary_pair_counts_original_records():
    from phase2.experiments.e08_report import binary_pair
    a=pd.DataFrame({'seed':[42,42,43,43],'row_id':[0,1,0,1],'correct':[1,0,1,0],'cost':[1,1,1,1]})
    b=a.copy();b['correct']=0;b['cost']=0
    result=binary_pair(a,b,np.array([[2,0],[1,1],[0,2]]))
    assert result['accuracy_difference']==.5 and result['cost_difference']==1
    with pytest.raises(ValueError): binary_pair(a,b.iloc[1:],np.ones((3,2)))


def test_end_to_end_classification_and_reliability_on_development_fixtures(tmp_path,monkeypatch):
    import joblib
    fit,dev,_,_=e.load_permitted_data()
    models=joblib.load(e.P2/'results/gaussian/fitted_models.joblib')
    marker=tmp_path/'synthetic_manifest.json';marker.write_text('development-only rehearsal fixture')
    monkeypatch.setattr(e,'OUT',tmp_path);monkeypatch.setattr(e,'MANIFEST',marker);monkeypatch.setattr(e,'LOG',tmp_path/'log.jsonl')
    original=e._build_scenario_stream
    def first_two(*args,**kwargs):
        yield from __import__('itertools').islice(original(*args,**kwargs),2)
    monkeypatch.setattr(e,'_build_scenario_stream',first_two)
    monkeypatch.setattr(e,'reliability_protocol',lambda cfg:[{'scenario':'clean__clean','calibration':'clean','evaluation':'clean','matched':True}])
    e.reliability_and_robustness({'classification_seeds':[42],'reliability_targets':[.9,.95]},models,
                               dev.iloc[:22],dev.iloc[22:44],fit)
    base=tmp_path/'classification_reliability'
    assert json.loads((base/'seed42_complete.json').read_text())['status']=='complete'
    assert len(pd.read_csv(base/'classification_metrics_seed42.csv'))==18
    assert len(list((base/'final').glob('*.json')))==12
    assert len(pd.read_csv(base/'reliability_rows_seed42.csv.gz'))==12*22


def test_end_to_end_terminal_calibration_on_development_fixtures(tmp_path,monkeypatch):
    import joblib
    fit,dev,_,_=e.load_permitted_data();models=joblib.load(e.P2/'results/gaussian/fitted_models.joblib')
    marker=tmp_path/'synthetic_manifest.json';marker.write_text('development-only rehearsal fixture')
    monkeypatch.setattr(e,'OUT',tmp_path);monkeypatch.setattr(e,'MANIFEST',marker);monkeypatch.setattr(e,'LOG',tmp_path/'log.jsonl')
    def small_grid(cfg,seed,scenario):
        return [dict(family='synthetic',model='M8_noise_aware',method='global',cost_schedule='B',budget=7,
                     policy=policy,case_id='synthetic_'+policy) for policy in ['A1','A8','A9']]
    monkeypatch.setattr(e,'cases',small_grid)
    e.acquisition({'acquisition_seeds':[42],'acquisition_conditions':['noisy'],'terminal_targets':[.9,.95],
                   'terminal_methods':['global','mondrian']},models,dev.iloc[:22],dev.iloc[22:44],fit)
    base=tmp_path/'acquisition';assert (base/'42_noisy_complete.json').exists()
    outcomes=pd.read_csv(base/'42_noisy_rows.csv.gz')
    assert len(outcomes)==3*22*4 and set(outcomes.row_id)==set(dev.iloc[22:44].index)
    assert len(list((base/'final').glob('*.json')))==12
    assert outcomes.cost.between(0,7).all()
