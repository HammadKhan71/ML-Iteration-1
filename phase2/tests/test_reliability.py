import json
import numpy as np
import pandas as pd
import pytest
import yaml

from phase2.experiments import e06_reliability as e
from phase2.experiments.e06_analysis import cluster_vectors, paired_difference, intervals, conditional_group_intervals, set_type_distribution
from phase2.src.conformal import TemperatureScaler
from phase2.src.corruption import FEATURES, fit_feature_statistics, fit_noise_scales
from phase2.src.gaussian import MarginalGaussianClassifier


def test_stratified_development_split_integrity():
    _,dev,parts,_=e.load_permitted_data()
    a=e.make_split(dev,202606);b=e.make_split(dev,202606)
    assert a==b and len(a['calibration'])==len(a['evaluation'])==121
    assert not set(a['calibration'])&set(a['evaluation'])
    assert set(sum(a.values(),[]))==set(parts['policy'])
    assert not set(sum(a.values(),[]))&set(parts['calibration']+parts['test'])
    assert dev.loc[a['calibration']].label.value_counts().between(5,6).all()


@pytest.fixture
def example():
    rng=np.random.default_rng(19)
    fit=pd.DataFrame(rng.normal(size=(90,7)),columns=FEATURES,index=np.arange(1000,1090))
    fit['label']=np.repeat(['a','b','c'],30)
    dev=pd.DataFrame(rng.normal(size=(40,7)),columns=FEATURES,index=np.arange(2000,2040))
    dev['label']=np.resize(['a','b','c'],40)
    split={'calibration':list(range(2000,2020)),'evaluation':list(range(2020,2040))}
    cfg={'models':['M4_GNB_marginal','M7_full_marginal','M8_noise_aware'],
         'conditions':{'clean':{'kind':'clean'},'MCAR30':{'kind':'MCAR','rate':.3},
                       'weather':{'kind':'structured','mask':'S2_weather_only'}},
         'mismatches':[['clean','MCAR30']], 'coverage_targets':[.9], 'min_support':20,
         'temperature_seed':202606}
    return fit,dev,split,cfg


def test_matched_independent_streams_and_shared_protocol(example):
    fit,dev,split,cfg=example
    stats,scales=fit_feature_statistics(fit[FEATURES]),fit_noise_scales(fit[FEATURES])
    a=e.seed_inputs(dev,split,cfg,42,stats,scales)
    b=e.seed_inputs(dev,split,cfg,42,stats,scales)
    assert all(e.observation_hash(a[k])==e.observation_hash(b[k]) for k in a)
    cal=a[('calibration','MCAR30')];ev=a[('evaluation','MCAR30')]
    assert cal.metadata['seed']!=ev.metadata['seed']
    assert not np.array_equal(cal.observation_mask,ev.observation_mask)
    protocol=e.protocol(cfg)
    assert sum(p['matched'] for p in protocol)==3
    mismatch=protocol[-1]
    assert mismatch['calibration']=='clean' and mismatch['evaluation']=='MCAR30' and not mismatch['matched']


def test_oof_temperature_never_reads_development_labels(example,tmp_path):
    fit,dev,split,cfg=example
    scalers=e.fit_temperatures(fit,cfg,['a','b','c'],tmp_path)
    meta=json.loads((tmp_path/'temperature_metadata.json').read_text())
    assert all(set(m['rows'])==set(fit.index) for m in meta['models'])
    assert all(m['partition']=='fit_oof' for m in meta['models'])
    seen=[]
    for fold in meta['folds']:
        assert not set(fold['train_rows'])&set(fold['validation_rows'])
        seen.extend(fold['validation_rows'])
    assert sorted(seen)==sorted(fit.index)
    assert all(s.temperature>0 for s in scalers.values())


def test_small_experiment_artifacts_provenance_fallback_and_reproduction(example,tmp_path):
    fit,dev,split,cfg=example
    models={m:MarginalGaussianClassifier('diag' if m.startswith('M4') else 'full',shrinkage=.5).fit(fit[FEATURES],fit.label)
            for m in cfg['models']}
    scalers={}
    for model_id,model in models.items():
        scalers[model_id]=TemperatureScaler().fit(model.predict_proba(fit[FEATURES]),fit.label,model.classes_,partition='fit_oof')
    stats,scales=fit_feature_statistics(fit[FEATURES]),fit_noise_scales(fit[FEATURES])
    e.run_seed(43,dev,split,models,scalers,cfg,['a','b','c'],stats,scales,tmp_path)
    first=pd.read_csv(tmp_path/'outcomes_seed43.csv.gz')
    metrics=pd.read_csv(tmp_path/'metrics_seed43.csv')
    assert len(first)==4*3*2*2*20
    assert first.groupby(['scenario','seed']).evaluation_hash.nunique().max()==1
    assert set(first.row_id)==set(split['evaluation'])
    assert {'prediction_set','covered','set_size','group','threshold_id','evaluation_hash'}<=set(first.columns)
    calc=first.groupby(['scenario','model','scaling','method','target']).agg(coverage=('covered','mean'),mean_set_size=('set_size','mean'))
    pd.testing.assert_frame_equal(calc,metrics.set_index(['scenario','model','scaling','method','target'])[
        ['coverage','mean_set_size']].sort_index(),check_exact=False)
    thresholds=json.loads((tmp_path/'thresholds_seed43.json').read_text())
    assert all(t['provenance']['row_ids']==split['calibration'] for t in thresholds)
    assert all(t['stage']=='provisional' for t in thresholds)
    assert set(first.threshold_id)<=set(t['threshold_id'] for t in thresholds)
    assert e.validate_seed(tmp_path,43,split,['a','b','c'])['provenance_and_aggregation_verified']
    sparse=first[first.fallback=='insufficient_support']
    assert len(sparse)>0 and (sparse.set_size==3).all()
    e.run_seed(43,dev,split,models,scalers,cfg,['a','b','c'],stats,scales,tmp_path)
    pd.testing.assert_frame_equal(first,pd.read_csv(tmp_path/'outcomes_seed43.csv.gz'))
    thresholds[0]['provenance']['row_ids']=split['evaluation']
    (tmp_path/'thresholds_seed43.json').write_text(json.dumps(thresholds))
    with pytest.raises(ValueError,match='provenance'):
        e.validate_seed(tmp_path,43,split,['a','b','c'])


def test_cluster_intervals_analytic_and_paired_alignment():
    a=pd.DataFrame({'seed':[42,42,43,43],'row_id':[1,2,1,2],
        'covered':[1,0,1,0],'set_size':[1,2,1,2],'empty':[0]*4,'singleton':[1,0,1,0],
        'singleton_correct':[1,0,1,0],'full':[0]*4,'abstain':[0,1,0,1]})
    weights=np.array([[2,0],[1,1],[0,2]])
    v=cluster_vectors(a)
    assert len(v)==2
    result=intervals(v,weights)
    assert result['coverage']==.5 and result['mean_set_size']==1.5
    assert result['singleton_accuracy']==1
    assert result['undefined_singleton_bootstrap_replicates']==1
    same=paired_difference(a,a.iloc[::-1],weights)
    assert same['coverage']==0 and same['mean_set_size_lo']==0
    b=a.copy();b.covered=0
    assert paired_difference(a,b,weights)['coverage']==.5
    with pytest.raises(ValueError): paired_difference(a,b.iloc[1:],weights)
    with pytest.raises(ValueError): cluster_vectors(pd.concat([a,a.iloc[[0]]]))


def test_outcome_coverage_and_set_bit_schema():
    sets=np.array([[1,0,1],[0,0,0]],bool)
    p=np.array([[.5,.1,.4],[.2,.7,.1]])
    frame=e.outcome_frame(sets,p,['c','b'],[4,5],np.ones((2,7),bool),['a','b','c'])
    assert frame.covered.tolist()==[1,0]
    assert frame.set_bits.tolist()==[5,0]
    assert frame.set_size.tolist()==[2,0]
    assert json.loads(frame.prediction_set.iloc[0])==['a','c']


def test_group_intervals_keep_absent_members_in_cluster_draws():
    frame=pd.DataFrame({'row_id':[1,2,1,2],'covered':[1,0,1,1],
                        'set_size':[1,0,1,2],'group':['G1','G2','G1','G2']})
    weights=np.array([[2,0],[1,1],[0,2]])
    result=conditional_group_intervals(frame,'G1',[1,2],weights)
    assert result['coverage_lo']==result['coverage_hi']==1
    assert result['mean_set_size_lo']==1
    assert result['undefined_group_bootstrap_replicates']==1
    absent=conditional_group_intervals(frame,'G3',[1,2],weights)
    assert absent['coverage_lo'] is None and absent['undefined_group_bootstrap_replicates']==3


def test_predeclared_config_support_targets_and_seed_grid():
    cfg=yaml.safe_load((e.P2/'configs/reliability.yaml').read_text())
    assert cfg['min_support']==20
    assert cfg['seeds']==list(range(42,52))
    assert cfg['coverage_targets']==[.8,.9,.95,.99]
    assert len(e.protocol(cfg))==33
    assert cfg['temperature']=='clean_fit_only_3fold_oof'


def test_set_distribution_accepts_categorical_artifact_columns():
    frame=pd.DataFrame({'model':pd.Categorical(['M4_GNB_marginal']*4),
        'method':pd.Categorical(['global']*4),'set_size':[0,1,2,22]})
    distribution=set_type_distribution(frame)
    assert set(distribution.columns)=={'empty','singleton','multi_label','full'}
    assert distribution.loc['M4 global'].tolist()==[.25]*4
    assert distribution.sum(axis=1).iloc[0]==1
