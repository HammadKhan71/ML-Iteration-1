"""Frozen access controls and numerically equivalent acquisition caches."""
import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .acquisition import AcquisitionEngine,PublicState
from .foundation import FEATURES


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def append_access(path,event,**details):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf-8') as f:
        f.write(json.dumps({'timestamp_utc':datetime.now(timezone.utc).isoformat(),
                            'event':event,**details},allow_nan=False)+'\n')


def verify_freeze(manifest_path,root):
    path=Path(manifest_path)
    marker=path.with_suffix('.sha256')
    if not path.exists() or not marker.exists(): raise ValueError('Verified freeze required before reserved access')
    if digest(path)!=marker.read_text().strip(): raise ValueError('Freeze manifest changed')
    value=json.loads(path.read_text())
    if value['status']!='frozen': raise ValueError('Manifest is not frozen')
    for relative,expected in value['hashes'].items():
        if digest(Path(root)/relative)!=expected: raise ValueError('Frozen input/code changed: '+relative)
    return value


def load_reserved(root,manifest_path,partition,access_log):
    root=Path(root)
    if partition not in {'calibration','test'}: raise ValueError('Reserved partition must be explicit')
    freeze=verify_freeze(manifest_path,root)
    indices=freeze['partitions'][partition]
    source=root/'phase2/data/Crop_recommendation.csv'
    append_access(access_log,'reserved_read_start',partition=partition,row_count=len(indices),
                  freeze_sha256=digest(manifest_path))
    keep=set(indices)
    frame=pd.read_csv(source,skiprows=lambda line:line>0 and line-1 not in keep)
    if list(frame.columns)!=FEATURES+['label'] or len(frame)!=len(indices): raise ValueError('Reserved schema/size mismatch')
    frame.index=sorted(indices)
    frame=frame.loc[indices]
    append_access(access_log,'reserved_read_complete',partition=partition,row_count=len(frame))
    return frame


class CachedAcquisitionEngine(AcquisitionEngine):
    """Cache pure functions of PUBLIC observations, never labels or latent values.

    Affordability is filtered after candidate computation. Each action has its
    own reset common RNG, so computing an extra unaffordable candidate cannot
    change any affordable candidate's draws or utilities.
    """
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.state_cache={}

    def evaluate(self,state):
        key=(state.values.tobytes(),state.mask.tobytes(),state.observed_variance.tobytes())
        if key not in self.state_cache: self.state_cache[key]=super().evaluate(state)
        return self.state_cache[key]

    def candidates(self,state,count,seed,current=None):
        max_cost=max((a.cost for a in state.actions),default=0.)
        unrestricted=PublicState(state.values,state.mask,state.observed_variance,state.future_variance,
                                 max_cost,state.purchased,state.actions)
        rows=super().candidates(unrestricted,count,seed,current)
        return [r for r in rows if r['cost']<=state.remaining_budget+1e-10]


def compact_episode(trace,label):
    terminal=trace['steps'][-1]['current']
    return {'row_id':trace['metadata']['row_id'],'probabilities':trace['terminal_probabilities'],
        'mask':trace['terminal_mask'],'point_prediction':trace['terminal_prediction'],
        'true_label':label,'cost':trace['cost'],'purchased':trace['purchased_measurements'],
        'stop_reason':trace['stop_reason'],'initial_set_size':trace['initial_prediction']['size'],
        'provisional_size':len(trace['terminal_set']),
        'action_sequence':[s['action'] for s in trace['steps'] if s['action'] is not None],
        'runtime_seconds':sum(s['decision_seconds'] for s in trace['steps']),
        'provisional_covered':label in trace['terminal_set']}


def pareto_frontier(frame,benefit,cost='mean_cost'):
    """Retain all nondominated rows; exact ties are retained as equivalent."""
    keep=[]
    for i,row in frame.iterrows():
        dominates=(frame[cost]<=row[cost])&(frame[benefit]>=row[benefit])&(
            (frame[cost]<row[cost])|(frame[benefit]>row[benefit]))
        if not dominates.any(): keep.append(i)
    return frame.loc[keep].copy()
