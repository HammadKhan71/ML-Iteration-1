from dataclasses import fields
import inspect
import json

import numpy as np
import pandas as pd
import pytest

from phase2.src.acquisition import (SOIL,WEATHER,FEATURES,PublicState,Action,CostSchedule,
    MeasurementEnvironment,ConditionalGaussianSampler,AcquisitionEngine,OrdinaryPolicy,StopRules,
    all_subsets,stable_cholesky,guarded_set_loss,entropy,pick_candidate,stop_reason,
    run_episode,canonical_trace)
from phase2.src.acquisition_oracle import OraclePolicy,oracle_plan
from phase2.src.gaussian import MarginalGaussianClassifier
from phase2.src.conformal import ConformalPredictor


def model_fixture(diag=False,standardize=False):
    rng=np.random.default_rng(13)
    model=MarginalGaussianClassifier('diag' if diag else 'full',shrinkage=1 if diag else .5,
                                    standardize=standardize).fit(rng.normal(size=(80,7)),['a']*40+['b']*40)
    cov=np.eye(7)*2
    if not diag:
        cov[0,1]=cov[1,0]=.7
        cov[0,3]=cov[3,0]=.8
        cov[1,3]=cov[3,1]=.4
    model.covariances_=np.array([cov,cov*1.2])
    model.means_=np.array([np.zeros(7),np.ones(7)*1.5])
    model.class_prior_=np.array([.3,.7]);model.log_class_prior_=np.log(model.class_prior_)
    model._factor_cache={}
    return model


def state_fixture(count=1,noise=.4,future=.2):
    mask=np.zeros(7,bool);mask[[3,4,6][:count]]=True
    values=np.where(mask,1.1,np.nan)
    return PublicState(values,mask,np.where(mask,noise,0),np.ones(7)*future,11,(),
                       CostSchedule('B',{0:4,1:3,2:3,5:1},7).actions(mask))


def engine_fixture(mondrian=False,threshold=.7):
    model=model_fixture()
    cp=ConformalPredictor(model.classes_,.1,mondrian,min_support=1)
    p=np.tile([.8,.2],(40,1))
    masks=np.ones((40,7),bool);masks[:20,:3]=False
    cp.fit(p,['a']*40,masks,provenance={'fixture':True})
    for v in cp.thresholds.values(): v['threshold']=threshold
    if mondrian: cp.thresholds['G2']['threshold']=.8;cp.thresholds['G3']['threshold']=.2
    return AcquisitionEngine(model,cp,'fixture','synthetic_provisional')


@pytest.mark.parametrize('standardize',[False,True])
def test_conditional_mean_and_covariance_against_independent_reference(standardize):
    model=model_fixture(standardize=standardize);state=state_fixture()
    sampler=ConditionalGaussianSampler(model)
    means,covs,_=sampler.parameters(state,(0,1))
    # Convert the ENTIRE fitted joint to original units independently, then condition.
    joint_cov=model.covariances_[0]*np.outer(model.scale_,model.scale_)
    joint_mean=model.means_[0]*model.scale_+model.scale_mean_
    s=np.flatnonzero(state.mask);j=np.array([0,1])
    a=joint_cov[np.ix_(s,s)]+np.diag(state.observed_variance[s])
    gain=joint_cov[np.ix_(j,s)]@np.linalg.inv(a)
    expected_mean=joint_mean[j]+gain@(state.values[s]-joint_mean[s])
    expected_cov=joint_cov[np.ix_(j,j)]-gain@joint_cov[np.ix_(s,j)]+np.diag(state.future_variance[j])
    np.testing.assert_allclose(means[0],expected_mean,atol=1e-10)
    np.testing.assert_allclose(covs[0],expected_cov,atol=1e-10)


def test_noisy_observation_and_future_noise_have_distinct_effects():
    model=model_fixture();s=state_fixture(noise=.4,future=.2)
    means,covs,_=ConditionalGaussianSampler(model).parameters(s,(0,))
    assert means[0,0]==pytest.approx(.8/2.4*1.1)
    assert covs[0,0,0]==pytest.approx(2-.8**2/2.4+.2)
    other=state_fixture(noise=.4,future=.9)
    means2,covs2,_=ConditionalGaussianSampler(model).parameters(other,(0,))
    np.testing.assert_allclose(means,means2)
    assert covs2[0,0,0]-covs[0,0,0]==pytest.approx(.7)


def test_diagonal_conditional_and_noise_ignorant_baseline():
    model=model_fixture(diag=True);state=state_fixture()
    means,covs,_=ConditionalGaussianSampler(model).parameters(state,(0,1))
    np.testing.assert_allclose(means[0],[0,0])
    np.testing.assert_allclose(covs[0],np.eye(2)*2.2)
    means,covs,_=ConditionalGaussianSampler(model,False).parameters(state,(0,1))
    np.testing.assert_allclose(covs[0],np.eye(2)*2)


def test_joint_bundle_sample_moments_keep_correlations():
    model=model_fixture();state=state_fixture();sampler=ConditionalGaussianSampler(model)
    means,covs,_=sampler.parameters(state,(0,1,2))
    samples,codes=sampler.sample(state,(0,1,2),70000,9,posterior=[1,0])
    assert (codes==0).all()
    np.testing.assert_allclose(samples.mean(0),means[0],atol=.025)
    np.testing.assert_allclose(np.cov(samples,rowvar=False),covs[0],atol=.035)
    assert np.cov(samples,rowvar=False)[0,1]>.4


def test_posterior_weighted_mixture_moments():
    model=model_fixture();state=state_fixture();sampler=ConditionalGaussianSampler(model)
    means,covs,_=sampler.parameters(state,(0,1));weights=np.array([.2,.8])
    sample,codes=sampler.sample(state,(0,1),80000,15,weights)
    expected=weights@means
    covariance=sum(w*(cov+np.outer(mean-expected,mean-expected)) for w,mean,cov in zip(weights,means,covs))
    assert (codes==1).mean()==pytest.approx(.8,abs=.006)
    np.testing.assert_allclose(sample.mean(0),expected,atol=.025)
    np.testing.assert_allclose(np.cov(sample,rowvar=False),covariance,atol=.04)


def test_all_missing_uses_prior_and_unconditional_distribution():
    model=model_fixture();state=state_fixture(count=0);sampler=ConditionalGaussianSampler(model)
    means,covs,_=sampler.parameters(state,(0,1))
    np.testing.assert_allclose(means,model.means_[:,:2])
    np.testing.assert_allclose(covs[0],model.covariances_[0,:2,:2]+np.eye(2)*.2)
    _,codes=sampler.sample(state,(0,),50000,30)
    assert (codes==1).mean()==pytest.approx(.7,abs=.008)


def test_nested_mc_draws_and_cache_do_not_depend_on_hidden_values():
    model=model_fixture();state=state_fixture();sampler=ConditionalGaussianSampler(model)
    a,ca=sampler.sample(state,(0,1),32,42)
    b,cb=sampler.sample(state,(0,1),256,42)
    np.testing.assert_array_equal(a,b[:32]);np.testing.assert_array_equal(ca,cb[:32])
    assert len(sampler.cache)==1


@pytest.mark.parametrize('bad',[np.ones(7,int),np.ones(6,bool)])
def test_observation_mask_shape_and_type_rejected(bad):
    with pytest.raises(ValueError): PublicState(np.ones(7),bad,np.zeros(7),np.zeros(7),1,(),())


def test_state_mask_consistency_negative_variance_and_budget():
    with pytest.raises(ValueError): PublicState(np.ones(7),np.zeros(7,bool),np.zeros(7),np.zeros(7),1,(),())
    with pytest.raises(ValueError): state=PublicState(np.ones(7),np.ones(7,bool),-np.ones(7),np.zeros(7),1,(),())
    with pytest.raises(ValueError): PublicState(np.ones(7),np.ones(7,bool),np.zeros(7),np.zeros(7),-1,(),())
    with pytest.raises(ValueError): ConditionalGaussianSampler(model_fixture()).parameters(state_fixture(),(3,))


def test_bundle_overlap_accounting_and_no_duplicate_reveal():
    costs=CostSchedule('C',{0:4,1:3,2:3,5:1},7)
    mask=np.zeros(7,bool);mask[list(WEATHER)]=True
    env=MeasurementEnvironment(np.arange(7.),mask,costs,11,42)
    env.purchase('N');event=env.purchase('NPK')
    assert event['new_features']==['P','K'] and event['cost']==pytest.approx(4.2)
    assert env.spent==pytest.approx(8.2)
    assert env.public_state().purchased==(0,1,2)
    with pytest.raises(ValueError): env.purchase('NPK')
    with pytest.raises(ValueError): env.purchase('N')
    env.purchase('ph');assert env.spent==pytest.approx(9.2)


def test_unaffordable_purchase_is_atomic_and_budget_bounds():
    costs=CostSchedule('B',{0:4,1:3,2:3,5:1})
    mask=np.zeros(7,bool);mask[list(WEATHER)]=True
    env=MeasurementEnvironment(np.arange(7.),mask,costs,1,42)
    with pytest.raises(ValueError): env.purchase('N')
    assert env.spent==0 and not env.public_state().mask[0] and not env.history
    env.purchase('ph');assert env.public_state().remaining_budget==0
    with pytest.raises(ValueError): env.purchase('P')


def test_noisy_purchase_is_not_silently_clean_and_higher_quality_is_explicit():
    costs=CostSchedule('A',{j:1 for j in SOIL});mask=np.zeros(7,bool);mask[list(WEATHER)]=True
    reference=np.arange(7.)
    noisy=MeasurementEnvironment(reference,mask,costs,4,4,initial_variance=np.ones(7))
    noisy.purchase('N');assert noisy.public_state().values[0]!=reference[0]
    assert noisy.public_state().observed_variance[0]==1
    accurate=MeasurementEnvironment(reference,mask,costs,4,4,initial_variance=np.ones(7),future_variance=np.zeros(7))
    accurate.purchase('N');assert accurate.public_state().values[0]==reference[0]
    assert accurate.public_state().observed_variance[0]==0


def test_action_order_does_not_change_measurement_realizations():
    costs=CostSchedule('A',{j:1 for j in SOIL});mask=np.zeros(7,bool)
    a=MeasurementEnvironment(np.arange(7.),mask,costs,4,42,initial_variance=np.ones(7))
    b=MeasurementEnvironment(np.arange(7.),mask,costs,4,42,initial_variance=np.ones(7))
    a.purchase('N');a.purchase('P');b.purchase('P');b.purchase('N')
    np.testing.assert_array_equal(a.public_state().values,b.public_state().values)


def test_static_all16_subsets_exact_reachability_and_bundle_full_cost():
    subsets=all_subsets();assert len(subsets)==len(set(subsets))==16 and () in subsets and SOIL in subsets
    costs=CostSchedule('C',{0:4,1:3,2:3,5:1},7);mask=np.zeros(7,bool);mask[list(WEATHER)]=True
    for subset in subsets:
        price,path=costs.route(mask,subset)
        env=MeasurementEnvironment(np.arange(7.),mask,costs,price,42)
        for action in path: env.purchase(action)
        assert set(env.public_state().purchased)==set(subset)
        assert env.spent==pytest.approx(price)
    assert costs.route(mask,SOIL)[0]==8
    assert costs.route(mask,(0,1))[0]==7
    mask[0]=True
    assert costs.route(mask,SOIL)[0]==pytest.approx(5.2)


def test_guarded_loss_never_rewards_empty_and_entropy_formula():
    np.testing.assert_array_equal(guarded_set_loss([0,1,2,22],22),[23,1,2,22])
    with pytest.raises(ValueError): guarded_set_loss([0],22,22)
    assert entropy([.5,.5])==pytest.approx(np.log(2))
    assert entropy([1,0])==0


def test_candidate_entropy_and_conformal_utility_independent_calculation():
    engine=engine_fixture();state=state_fixture(count=3)
    current=engine.evaluate(state);seed=81;count=100
    results=engine.candidates(state,count,seed,current)
    row=next(r for r in results if r['action']=='ph')
    action=next(a for a in state.actions if a.name=='ph')
    outcomes,_=engine.sampler.sample(state,action.features,count,seed,current['probabilities'])
    x=np.repeat(state.values[None,:],count,axis=0);x[:,5]=outcomes[:,0]
    mask=np.repeat(state.mask[None,:],count,axis=0);mask[:,5]=True
    variance=np.repeat(state.observed_variance[None,:],count,axis=0);variance[:,5]=state.future_variance[5]
    p=engine.posterior(x,mask,variance);sizes=engine.cp.set_sizes(p,mask)
    set_mean=np.where(sizes==0,3,sizes).mean()
    entropy_mean=np.where(sizes==0,np.log(2)+1,entropy(p)).mean()
    assert row['expected_guarded_loss']==pytest.approx(set_mean)
    assert row['A8_utility']==pytest.approx((current['guarded_loss']-set_mean)/action.cost)
    assert row['A7_utility']==pytest.approx(current['guarded_loss']-set_mean)
    assert row['A6_utility']==pytest.approx((current['entropy_loss']-entropy_mean)/action.cost)


def test_tie_breaking_and_mondrian_transition_reporting():
    assert pick_candidate([{'action':'P','u':1},{'action':'N','u':1}],'u')['action']=='N'
    engine=engine_fixture(mondrian=True);state=state_fixture(count=3)
    rows=engine.candidates(state,32,5)
    bundle=next(r for r in rows if r['action']=='NPK')
    assert bundle['threshold_changed'] and bundle['threshold_after']==.2
    assert bundle['observation_count_transition']==[3,6]


def test_stopping_confidence_singletons_and_empty_are_separate():
    state=state_fixture(count=3)
    empty={'size':0,'probabilities':np.array([1.,0.])}
    assert stop_reason(state,empty,StopRules(.5,True)) is None
    singleton={'size':1,'probabilities':np.array([.6,.4])}
    assert stop_reason(state,singleton,StopRules(None,True))=='provisional_singleton'
    assert stop_reason(state,singleton,StopRules(.5,False))=='confidence_reached'
    zero=PublicState(state.values,state.mask,state.observed_variance,state.future_variance,0,(),state.actions)
    assert stop_reason(zero,empty,StopRules())=='budget_exhausted'
    tiny=PublicState(state.values,state.mask,state.observed_variance,state.future_variance,.1,(),state.actions)
    assert stop_reason(tiny,empty,StopRules())=='no_affordable_measurements'


def test_public_state_and_policy_spy_isolate_hidden_values_and_labels(monkeypatch):
    costs=CostSchedule('A',{j:1 for j in SOIL});mask=np.zeros(7,bool);mask[list(WEATHER)]=True
    a=np.arange(7.);b=a.copy();b[list(SOIL)]+=10000
    e1=MeasurementEnvironment(a,mask,costs,4,42);e2=MeasurementEnvironment(b,mask,costs,4,42)
    engine=engine_fixture();policy=OrdinaryPolicy('A8',engine,count=32)
    d1=policy.decide(e1.public_state(),17,0);d2=policy.decide(e2.public_state(),17,0)
    for key in ['action','candidates','stop_reason']: assert d1[key]==d2[key]
    names={f.name for f in fields(PublicState)}
    assert not names&{'label','true_label','reference','latent','future_values','future_noise_realizations'}
    assert set(inspect.signature(policy.decide).parameters)=={'state','seed','step'}
    assert 'true_label' not in inspect.signature(MeasurementEnvironment).parameters
    original=policy.decide;seen=[]
    def spy(state,seed,step):
        assert isinstance(state,PublicState)
        assert np.isnan(state.values[~state.mask]).all()
        seen.append(state.mask.copy())
        return original(state,seed,step)
    monkeypatch.setattr(policy,'decide',spy)
    monkeypatch.setattr(e1,'privileged_oracle_values',lambda: (_ for _ in ()).throw(AssertionError('Oracle leak')))
    trace=run_episode(e1,policy,42)
    assert seen and not trace['privileged']
    assert 'true_label' not in json.dumps(trace) and 'reference' not in json.dumps(trace)


@pytest.mark.parametrize('policy_name',[f'A{i}' for i in range(9)])
def test_all_ordinary_policy_traces_replay_without_overspend(policy_name):
    engine=engine_fixture();costs=CostSchedule('A',{j:1 for j in SOIL})
    mask=np.zeros(7,bool);mask[list(WEATHER)]=True
    def env(): return MeasurementEnvironment(np.arange(7.),mask,costs,4,42)
    plan=('N','P','K','ph') if policy_name in {'A0','A5'} else ()
    policy=OrdinaryPolicy(policy_name,engine,count=32,plan=plan)
    a=run_episode(env(),policy,11);b=run_episode(env(),policy,11)
    assert canonical_trace(a)==canonical_trace(b)
    assert 0<=a['cost']<=4 and a['purchased_measurements']<=4
    assert a['terminal_set']==a['steps'][-1]['current']['set']


def test_oracle_isolation_and_optimistic_reference_replay():
    with pytest.raises(ValueError): OrdinaryPolicy('A9',engine_fixture())
    engine=engine_fixture();costs=CostSchedule('A',{j:1 for j in SOIL});state=state_fixture(count=3)
    plan=oracle_plan(engine,state,np.arange(7.),'a',costs)
    assert isinstance(plan,tuple)
    policy=OraclePolicy(engine,plan)
    assert policy.name=='A9'
    with pytest.raises(ValueError): oracle_plan(engine,state,np.arange(7.),'unknown',costs)


def test_covariance_stability_and_candidate_validation():
    assert np.isfinite(stable_cholesky(np.zeros((2,2)))).all()
    with pytest.raises(ValueError): stable_cholesky([[1,2],[2,1]])
    sampler=ConditionalGaussianSampler(model_fixture())
    with pytest.raises(ValueError): sampler.parameters(state_fixture(),(0,0))
    with pytest.raises(ValueError): sampler.sample(state_fixture(),(0,),0,1)
    with pytest.raises(ValueError): sampler.sample(state_fixture(),(0,),4,1,posterior=[.4,.4])


def test_actual_development_roles_and_provisional_isolation(monkeypatch):
    from phase2.experiments.e07_acquisition import roles_from_e5
    from phase2.experiments.e05_conformal import load_permitted_data
    from phase2.experiments import e05_conformal
    original=e05_conformal.pd.read_csv
    parts=json.loads((e05_conformal.P2/'data/splits/foundation.json').read_text())['partitions']
    forbidden=set(parts['calibration']+parts['test'])
    def guarded(path,**kwargs):
        assert all(kwargs['skiprows'](i+1) for i in forbidden)
        return original(path,**kwargs)
    monkeypatch.setattr(e05_conformal.pd,'read_csv',guarded)
    _,dev,_,_=load_permitted_data();roles=roles_from_e5(dev,202607)
    assert [len(v) for v in roles.values()]==[121,99,22]
    assert len(set(sum(roles.values(),[])))==242
    assert not set(sum(roles.values(),[]))&forbidden
    assert dev.loc[roles['pilot']].label.nunique()==22
    cp=ConformalPredictor(['a','b'],stage='final')
    cp.fit([[.5,.5]],['a'],partition='final_calibration')
    with pytest.raises(ValueError): AcquisitionEngine(model_fixture(),cp,'x','not_provisional')


def test_prepare_registry_and_all_static_subsets_with_synthetic_data(tmp_path,monkeypatch):
    from phase2.experiments import e07_acquisition as e
    import yaml
    cfg=yaml.safe_load((e.P2/'configs/acquisition.yaml').read_text())
    cfg['models']=['M8_noise_aware'];cfg['methods']=['global'];cfg['pilot_scenarios']=['clean']
    rng=np.random.default_rng(8)
    dev=pd.DataFrame(rng.normal(size=(242,7)),columns=FEATURES);dev['label']=np.resize(['a','b'],242)
    fit=pd.DataFrame(rng.normal(size=(80,7)),columns=FEATURES);fit['label']=['a']*40+['b']*40
    roles={'threshold':list(range(121)),'selection':list(range(121,220)),'pilot':list(range(220,242))}
    monkeypatch.setattr(e,'OUT',tmp_path)
    e.prepare(cfg,dev,fit,{'M8_noise_aware':model_fixture()},roles,'synthetic_fixture')
    registry=json.loads((tmp_path/'experiment_registry.json').read_text())
    assert registry['candidate_configuration_frozen_before_pilot']
    table=pd.read_csv(tmp_path/'static_all_16_subsets.csv')
    assert table.groupby(['method','target','cost_schedule','budget']).subset.nunique().eq(16).all()
    choices=json.loads((tmp_path/'static_choices.json').read_text())
    assert all(v['cost']<=float(k.split('|')[-1])+1e-10 for k,v in choices.items())
    for path in (tmp_path/'provisional').glob('*.json'):
        cp=ConformalPredictor.load(path)
        assert cp.provenance['row_ids']==roles['threshold'] and len(cp.provenance['mask_codes'])==121


def test_ordinary_episode_harness_does_not_read_true_label(monkeypatch):
    from phase2.experiments import e07_acquisition as e
    import yaml
    cfg=yaml.safe_load((e.P2/'configs/acquisition.yaml').read_text())
    dev=pd.DataFrame([np.arange(7.)],columns=FEATURES);dev['label']=['a']
    original=dev._get_value
    def guarded(index,col,*args,**kwargs):
        if col=='label': raise AssertionError('Ordinary harness accessed the evaluation label')
        return original(index,col,*args,**kwargs)
    monkeypatch.setattr(dev,'_get_value',guarded)
    monkeypatch.setattr(e,'oracle_plan',lambda *args: (_ for _ in ()).throw(AssertionError('Oracle crossed ordinary boundary')))
    engine=engine_fixture();confidence={'clean|fixture':{'cutoff':None}}
    a=e.run_one(dev,0,engine,'A8',cfg,{},'clean','A',4,np.ones(7),{},confidence)
    dev['label']=['b']
    b=e.run_one(dev,0,engine,'A8',cfg,{},'clean','A',4,np.ones(7),{},confidence)
    assert canonical_trace(a)==canonical_trace(b)
