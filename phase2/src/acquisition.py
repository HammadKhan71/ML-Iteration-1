"""Public-state acquisition policies and a label-free measurement simulator.

Policies receive PublicState only, never an Environment or its private truth.
All noise variances and observations use original feature units.
"""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import itertools
import json
import time

import numpy as np
from scipy.linalg import cho_solve

from .foundation import FEATURES

SOIL=(0,1,2,5)
WEATHER=(3,4,6)


def stable_seed(*parts):
    payload=json.dumps(parts,sort_keys=True,separators=(',',':')).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8],'little')


def readonly(value,dtype=float):
    out=np.array(value,dtype=dtype,copy=True)
    out.setflags(write=False)
    return out


def clean_json(value):
    if isinstance(value,np.ndarray): return clean_json(value.tolist())
    if isinstance(value,np.generic): return clean_json(value.item())
    if isinstance(value,dict): return {str(k):clean_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [clean_json(v) for v in value]
    if isinstance(value,float) and not np.isfinite(value):
        return None if np.isnan(value) else ('+infinity' if value>0 else '-infinity')
    return value


@dataclass(frozen=True)
class Action:
    name: str
    features: tuple
    cost: float


@dataclass(frozen=True)
class PublicState:
    values: np.ndarray
    mask: np.ndarray
    observed_variance: np.ndarray
    future_variance: np.ndarray
    remaining_budget: float
    purchased: tuple
    actions: tuple

    def __post_init__(self):
        for name in ['values','mask','observed_variance','future_variance']:
            dtype=bool if name=='mask' else float
            original=np.asarray(getattr(self,name))
            if name=='mask' and original.dtype!=bool: raise ValueError('Mask must be Boolean')
            if original.shape!=(7,): raise ValueError('State arrays must have seven features')
            object.__setattr__(self,name,readonly(original,dtype))
        if not np.array_equal(self.mask,~np.isnan(self.values)) or not np.isfinite(self.values[self.mask]).all():
            raise ValueError('Observation mask and values disagree')
        if not np.isfinite(self.observed_variance).all() or not np.isfinite(self.future_variance).all():
            raise ValueError('Noise variance must be finite')
        if (self.observed_variance<0).any() or (self.future_variance<0).any():
            raise ValueError('Negative measurement variance')
        if not np.isfinite(self.remaining_budget) or self.remaining_budget < -1e-10:
            raise ValueError('Invalid remaining budget')


class CostSchedule:
    def __init__(self,name,individual,bundle=None):
        self.name=name
        self.individual={int(k):float(v) for k,v in individual.items()}
        if set(self.individual)!=set(SOIL) or any(not np.isfinite(v) or v<=0 for v in self.individual.values()):
            raise ValueError('Positive costs for all four soil measurements required')
        if bundle is not None and (not np.isfinite(bundle) or bundle<=0): raise ValueError('Invalid bundle cost')
        self.bundle=None if bundle is None else float(bundle)
        self._route_cache={}

    def actions(self,mask):
        mask=np.asarray(mask,dtype=bool)
        actions=[Action(FEATURES[j],(j,),self.individual[j]) for j in SOIL if not mask[j]]
        if self.bundle is not None:
            new=tuple(j for j in (0,1,2) if not mask[j])
            if new:
                price=self.bundle*sum(self.individual[j] for j in new)/sum(self.individual[j] for j in (0,1,2))
                actions.append(Action('NPK',new,price))
        return tuple(sorted(actions,key=lambda a:a.name))

    def route(self,mask,target):
        """Cheapest route to EXACT target, never buying unwanted extra features."""
        mask=np.asarray(mask,dtype=bool)
        wanted=set(target)-set(np.flatnonzero(mask))
        if wanted-set(SOIL): raise ValueError('Only soil measurements can be purchased')
        key=(tuple(mask),tuple(sorted(wanted)))
        if key in self._route_cache: return self._route_cache[key]
        @lru_cache(None)
        def visit(remaining):
            if not remaining: return 0.,()
            current=mask.copy()
            for j in wanted-set(remaining): current[j]=True
            options=[]
            for action in self.actions(current):
                if set(action.features)<=set(remaining):
                    cost,path=visit(tuple(j for j in remaining if j not in action.features))
                    options.append((cost+action.cost,(action.name,)+path))
            return min(options,key=lambda pair:(round(pair[0],12),pair[1]))
        answer=visit(tuple(sorted(wanted)))
        self._route_cache[key]=answer
        return answer


def all_subsets():
    return [tuple(j for bit,j in enumerate(SOIL) if bits&(1<<bit)) for bits in range(16)]


class MeasurementEnvironment:
    """No labels. Realized errors are pre-drawn independently of policy/action order."""
    def __init__(self,reference,initial_mask,costs,budget,seed,initial_variance=None,
                 future_variance=None,assumed_initial=None,assumed_future=None):
        reference=np.asarray(reference,dtype=float)
        initial_mask=np.asarray(initial_mask)
        if reference.shape!=(7,) or not np.isfinite(reference).all(): raise ValueError('Finite reference required')
        if initial_mask.dtype!=bool or initial_mask.shape!=(7,): raise ValueError('Boolean mask required')
        if not np.isfinite(budget) or budget<0: raise ValueError('Invalid budget')
        def variance(value):
            a=np.zeros(7) if value is None else np.broadcast_to(np.asarray(value,dtype=float),(7,)).copy()
            if not np.isfinite(a).all() or (a<0).any(): raise ValueError('Invalid variance')
            return a
        iv=variance(initial_variance)
        fv=iv.copy() if future_variance is None else variance(future_variance)
        self.__reference=reference.copy()
        self.__actual_initial_variance=iv.copy()
        self.__actual_future_variance=fv.copy()
        self.__initial_error=np.random.default_rng(stable_seed(seed,'initial')).normal(size=7)*np.sqrt(iv)
        self.__future_error=np.random.default_rng(stable_seed(seed,'future')).normal(size=7)*np.sqrt(fv)
        self.__initial_values=reference+self.__initial_error
        self.__future_values=reference+self.__future_error
        self.__values=np.where(initial_mask,self.__initial_values,np.nan)
        self.__mask=initial_mask.copy()
        self.__assumed_initial=iv.copy() if assumed_initial is None else variance(assumed_initial)
        self.__assumed_future=(self.__assumed_initial.copy() if future_variance is None else fv.copy()) if assumed_future is None else variance(assumed_future)
        self.__observed_variance=np.where(initial_mask,self.__assumed_initial,0.)
        self.__costs=costs
        self.initial_budget=float(budget)
        self.spent=0.
        self.history=[]
        self.__purchased=[]

    def public_state(self):
        return PublicState(self.__values,self.__mask,self.__observed_variance,self.__assumed_future,
                           max(0.,self.initial_budget-self.spent),tuple(self.__purchased),self.__costs.actions(self.__mask))

    def purchase(self,name):
        actions={a.name:a for a in self.__costs.actions(self.__mask)}
        if name not in actions: raise ValueError('Unavailable or already observed measurement')
        action=actions[name]
        if action.cost>self.initial_budget-self.spent+1e-10: raise ValueError('Unaffordable measurement')
        # Charge before any future measurement is revealed.
        self.spent+=action.cost
        for j in action.features:
            self.__values[j]=self.__future_values[j]
            self.__mask[j]=True
            self.__observed_variance[j]=self.__assumed_future[j]
            self.__purchased.append(j)
        event={'action':name,'new_features':[FEATURES[j] for j in action.features],
               'revealed':{FEATURES[j]:float(self.__values[j]) for j in action.features},
               'cost':action.cost,'cumulative_cost':self.spent,'remaining_budget':self.initial_budget-self.spent}
        self.history.append(event)
        return event

    def privileged_oracle_values(self):
        """Harness/oracle only. This environment is NEVER supplied to ordinary policies."""
        return self.__reference.copy(),self.__future_values.copy()


def stable_cholesky(covariance):
    cov=(np.asarray(covariance)+np.asarray(covariance).T)*.5
    if not cov.size: return cov
    scale=max(float(np.diag(cov).max()),1.)
    if np.linalg.eigvalsh(cov).min() < -1e-8*scale:
        raise ValueError('Conditional covariance is materially indefinite')
    for jitter in [0.,1e-12,1e-10,1e-8,1e-6]:
        try: return np.linalg.cholesky(cov+np.eye(len(cov))*jitter*scale)
        except np.linalg.LinAlgError: pass
    raise ValueError('Conditional covariance factorization failed')


class ConditionalGaussianSampler:
    def __init__(self,model,noise_aware=True):
        self.model=model
        self.noise_aware=noise_aware
        self.cache={}

    def parameters(self,state,features):
        j=np.asarray(features,dtype=int)
        if not len(j) or len(set(j))!=len(j) or (j<0).any() or (j>=7).any() or state.mask[j].any():
            raise ValueError('Candidates must be unique unobserved features')
        s=np.flatnonzero(state.mask)
        m=self.model
        variance=state.observed_variance if self.noise_aware else np.zeros(7)
        future=state.future_variance if self.noise_aware else np.zeros(7)
        key=(state.mask.tobytes(),j.tobytes(),variance[s].tobytes(),future[j].tobytes())
        if key not in self.cache:
            gains=[];offsets=[];covs=[];chols=[]
            for mean,cov in zip(m.means_,m.covariances_):
                if len(s):
                    a=cov[np.ix_(s,s)]+np.diag(variance[s]/m.scale_[s]**2)
                    chol=stable_cholesky(a)
                    gain=cho_solve((chol,True),cov[np.ix_(s,j)]).T
                    conditional=cov[np.ix_(j,j)]-gain@cov[np.ix_(s,j)]
                    offset=mean[j]-gain@mean[s]
                else:
                    gain=np.empty((len(j),0));conditional=cov[np.ix_(j,j)].copy();offset=mean[j].copy()
                conditional=(conditional+conditional.T)*.5+np.diag(future[j]/m.scale_[j]**2)
                original_cov=conditional*np.outer(m.scale_[j],m.scale_[j])
                gains.append(gain);offsets.append(offset);covs.append(original_cov);chols.append(stable_cholesky(original_cov))
            self.cache[key]=(np.asarray(gains),np.asarray(offsets),np.asarray(covs),np.asarray(chols))
        gain,offset,covs,_=self.cache[key]
        z=(state.values[s]-m.scale_mean_[s])/m.scale_[s]
        means=(offset+np.einsum('cjs,s->cj',gain,z))*m.scale_[j]+m.scale_mean_[j]
        return means,covs.copy(),key

    def sample(self,state,features,count,seed,posterior=None):
        if not isinstance(count,int) or count<1: raise ValueError('Positive sample count required')
        means,_,key=self.parameters(state,features)
        if posterior is None:
            v=state.observed_variance if self.noise_aware else None
            posterior=self.model.predict_proba(state.values,state.mask[None,:],v)[0]
        posterior=np.asarray(posterior)
        if posterior.shape!=(len(means),) or not np.isfinite(posterior).all() or (posterior<0).any() or not np.isclose(posterior.sum(),1):
            raise ValueError('Invalid mixture weights')
        rng=np.random.default_rng(seed)
        # Nested draws for 32/64/100/128/256 comparisons and common draws across actions.
        width=max(256,count)
        u=rng.random(width)[:count]
        normals=rng.normal(size=(width,7))[:count, np.asarray(features)]
        cdf=np.cumsum(posterior);cdf[-1]=1.
        classes=np.searchsorted(cdf,u,side='right')
        chols=self.cache[key][3][classes]
        samples=means[classes]+np.einsum('nij,nj->ni',chols,normals)
        return samples,classes


def guarded_set_loss(sizes,class_count,penalty=None):
    penalty=class_count+1 if penalty is None else penalty
    if penalty<=class_count: raise ValueError('Empty sets must cost more than every nonempty set')
    sizes=np.asarray(sizes)
    return np.where(sizes==0,penalty,sizes).astype(float)


def entropy(p):
    p=np.asarray(p)
    return -np.sum(p*np.log(np.clip(p,1e-300,1)),axis=-1)


class AcquisitionEngine:
    def __init__(self,model,conformal,model_id,threshold_id,noise_aware=True,penalty=None,temperature=None):
        if list(model.classes_)!=conformal.classes or conformal.stage!='provisional':
            raise ValueError('Provisional thresholds and matching classes required')
        self.model=model;self.cp=conformal;self.model_id=model_id;self.threshold_id=threshold_id
        self.noise_aware=noise_aware;self.penalty=penalty;self.temperature=temperature
        self.sampler=ConditionalGaussianSampler(model,noise_aware)
        self.candidate_cache={}
        self.profile={'sampler_seconds':0.,'posterior_seconds':0.,'conformal_seconds':0.,'candidate_cache_hits':0}

    def posterior(self,values,mask,variance):
        t=time.perf_counter()
        p=self.model.predict_proba(values,mask,variance if self.noise_aware else None)
        if self.temperature is not None:
            p=self.temperature.transform(p,classes=self.model.classes_)
        self.profile['posterior_seconds']+=time.perf_counter()-t
        return p

    def evaluate(self,state):
        p=self.posterior(state.values,state.mask[None,:],state.observed_variance)[0]
        t=time.perf_counter();sets=self.cp.predict_sets(p[None,:],state.mask[None,:],classes=self.model.classes_)[0]
        self.profile['conformal_seconds']+=time.perf_counter()-t
        size=int(sets.sum())
        return {'probabilities':p,'set':np.asarray(self.model.classes_)[sets].tolist(),'size':size,
            'guarded_loss':float(guarded_set_loss(size,len(p),self.penalty)),
            'entropy_loss':float(entropy(p)) if size else float(np.log(len(p))+1),
            'threshold':float(self.cp.thresholds_for(1,state.mask[None,:])[0])}

    def candidates(self,state,count,seed,current=None):
        current=self.evaluate(state) if current is None else current
        key=(state.values.tobytes(),state.mask.tobytes(),state.observed_variance.tobytes(),state.future_variance.tobytes(),
             tuple((a.name,a.features,a.cost) for a in state.actions),state.remaining_budget,count,seed)
        if key in self.candidate_cache:
            self.profile['candidate_cache_hits']+=1
            return self.candidate_cache[key]
        records=[]
        for action in state.actions:
            if action.cost>state.remaining_budget+1e-10: continue
            t=time.perf_counter()
            samples,_=self.sampler.sample(state,action.features,count,seed,
                posterior=current['probabilities'])
            self.profile['sampler_seconds']+=time.perf_counter()-t
            x=np.repeat(state.values[None,:],count,axis=0)
            mask=np.repeat(state.mask[None,:],count,axis=0)
            variance=np.repeat(state.observed_variance[None,:],count,axis=0)
            j=list(action.features);x[:,j]=samples;mask[:,j]=True;variance[:,j]=state.future_variance[j]
            p=self.posterior(x,mask,variance)
            t=time.perf_counter();sizes=self.cp.set_sizes(p,mask,classes=self.model.classes_)
            self.profile['conformal_seconds']+=time.perf_counter()-t
            future_set=float(guarded_set_loss(sizes,len(p[0]),self.penalty).mean())
            future_entropy=float(np.where(sizes>0,entropy(p),np.log(p.shape[1])+1).mean())
            after=float(self.cp.thresholds_for(1,mask[:1])[0])
            records.append({'action':action.name,'features':[FEATURES[f] for f in action.features],
                'cost':action.cost,'expected_guarded_loss':future_set,'expected_entropy_loss':future_entropy,
                'set_reduction':current['guarded_loss']-future_set,'entropy_reduction':current['entropy_loss']-future_entropy,
                'A8_utility':(current['guarded_loss']-future_set)/action.cost,
                'A7_utility':current['guarded_loss']-future_set,
                'A6_utility':(current['entropy_loss']-future_entropy)/action.cost,
                'future_empty_rate':float((sizes==0).mean()),'threshold_after':after,
                'threshold_changed':after!=current['threshold'],
                'observation_count_transition':[int(state.mask.sum()),int(mask[0].sum())]})
        self.candidate_cache[key]=records
        return records


def pick_candidate(candidates,utility):
    if not candidates: return None
    best=max(row[utility] for row in candidates)
    return min((row for row in candidates if row[utility]>=best-1e-12),key=lambda row:row['action'])


@dataclass(frozen=True)
class StopRules:
    confidence: float | None=None
    singleton: bool=False
    positive_utility_tolerance: float=1e-12


def stop_reason(state,current,rules):
    if all(state.mask[j] for j in SOIL): return 'all_available_measurements_acquired'
    if state.remaining_budget<=1e-10: return 'budget_exhausted'
    if not any(a.cost<=state.remaining_budget+1e-10 for a in state.actions): return 'no_affordable_measurements'
    if current['size']>0:
        if rules.confidence is not None and max(current['probabilities'])>=rules.confidence: return 'confidence_reached'
        if rules.singleton and current['size']==1: return 'provisional_singleton'
    return None


class OrdinaryPolicy:
    """No simulator, true labels, latent values or realized future noise in this interface."""
    def __init__(self,name,engine,count=100,rules=None,fixed_order=('N','P','K','ph'),plan=()):
        if name not in [f'A{i}' for i in range(9)]: raise ValueError('Oracle is not an ordinary policy')
        self.name=name;self.engine=engine;self.count=count;self.rules=rules or StopRules()
        self.fixed_order=fixed_order;self.plan=tuple(plan)

    def decide(self,state,seed,step):
        current=self.engine.evaluate(state)
        result={'current':current,'candidates':[],'action':None,'stop_reason':None}
        if self.name=='A1': result['stop_reason']='no_acquisition';return result
        if self.name in {'A0','A5'}:
            if step>=len(self.plan):
                result['stop_reason']=('full_complete' if all(state.mask[j] for j in SOIL) else 'full_unaffordable') if self.name=='A0' else 'static_complete'
                return result
            action=next((a for a in state.actions if a.name==self.plan[step]),None)
            if action is None or action.cost>state.remaining_budget+1e-10:
                result['stop_reason']='planned_acquisition_unaffordable';return result
            result['action']=action.name;return result
        reason=stop_reason(state,current,self.rules)
        if reason: result['stop_reason']=reason;return result
        affordable=[a for a in state.actions if a.cost<=state.remaining_budget+1e-10]
        if self.name=='A2':
            action=affordable[int(np.random.default_rng(seed).integers(len(affordable)))]
        elif self.name=='A3': action=min(affordable,key=lambda a:(round(a.cost,12),a.name))
        elif self.name=='A4':
            action=min(affordable,key=lambda a:(self.fixed_order.index(a.name) if a.name in self.fixed_order else 99,a.name))
        else:
            candidates=self.engine.candidates(state,self.count,seed,current)
            result['candidates']=candidates
            selected=pick_candidate(candidates,self.name+'_utility')
            if selected is None or selected[self.name+'_utility']<=self.rules.positive_utility_tolerance:
                result['stop_reason']='no_positive_expected_utility';return result
            result['action']=selected['action'];return result
        result['action']=action.name
        return result


def state_record(state):
    return {'observed_values':state.values,'mask':state.mask,'observed_variance':state.observed_variance,
        'future_variance':state.future_variance,'remaining_budget':state.remaining_budget,
        'purchased_features':[FEATURES[j] for j in state.purchased],
        'available_actions':[{'action':a.name,'features':[FEATURES[j] for j in a.features],'cost':a.cost}
                             for a in state.actions]}


def run_episode(environment,policy,seed,metadata=None):
    trace={'metadata':metadata or {},'policy':policy.name,'seed':seed,'steps':[],
           'threshold_id':policy.engine.threshold_id,'privileged':policy.name=='A9'}
    initial=environment.public_state()
    trace['initial_state']=state_record(initial)
    trace['initial_prediction']=policy.engine.evaluate(initial)
    for step in range(6):
        state=environment.public_state()
        # CRN streams depend on public state mask, not policy identity or hidden truth.
        stream=stable_seed(seed,'decision',state.mask.tolist())
        t=time.perf_counter();decision=policy.decide(state,stream,step);elapsed=time.perf_counter()-t
        row={'step':step,'state':state_record(state),**decision,'decision_seconds':elapsed}
        if decision['action'] is None:
            row['updated_state']=state_record(state);row['updated_prediction']=decision['current']
            trace['steps'].append(row);trace['stop_reason']=decision['stop_reason'];break
        before=decision['current']['threshold']
        row['purchase']=environment.purchase(decision['action'])
        updated=environment.public_state();after=policy.engine.evaluate(updated)
        row['updated_state']=state_record(updated);row['updated_prediction']=after
        row['threshold_changed']=before!=after['threshold']
        row['observation_count_transition']=[int(state.mask.sum()),int(updated.mask.sum())]
        trace['steps'].append(row)
    else: raise AssertionError('Acquisition loop exceeded finite action bound')
    state=environment.public_state();terminal=policy.engine.evaluate(state)
    trace.update(terminal_prediction=str(policy.engine.model.classes_[int(np.argmax(terminal['probabilities']))]),
        terminal_set=terminal['set'],terminal_probabilities=terminal['probabilities'],terminal_mask=state.mask,
        cost=environment.spent,purchased_measurements=len(state.purchased),
        abstain=len(terminal['set'])!=1)
    return clean_json(trace)


def canonical_trace(trace):
    def drop(value):
        if isinstance(value,dict): return {k:drop(v) for k,v in value.items() if k!='decision_seconds'}
        if isinstance(value,list): return [drop(v) for v in value]
        return value
    return json.dumps(drop(trace),sort_keys=True,separators=(',',':'))
