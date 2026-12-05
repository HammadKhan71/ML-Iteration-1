"""Privileged optimistic reference, isolated from ordinary policy implementation."""
import numpy as np

from .acquisition import PublicState, all_subsets


def oracle_plan(engine,initial,future_values,true_label,costs):
    """Lexicographically favor a correct singleton, correct included top label,
    then lower cost, then true-class posterior and deterministic subset order.
    Knows future measurement realizations AND the true label, unlike A0-A8.
    """
    code=list(engine.model.classes_).index(true_label)
    options=[]
    for subset in all_subsets():
        price,path=costs.route(initial.mask,subset)
        if price>initial.remaining_budget+1e-10: continue
        x=initial.values.copy();mask=initial.mask.copy();v=initial.observed_variance.copy()
        for j in subset:
            if not mask[j]: x[j]=future_values[j];v[j]=initial.future_variance[j];mask[j]=True
        state=PublicState(x,mask,v,initial.future_variance,initial.remaining_budget-price,(),())
        result=engine.evaluate(state)
        correct=int(np.argmax(result['probabilities']))==code
        included=true_label in result['set']
        key=(not(correct and included and result['size']==1),not(correct and included),
             price,-float(result['probabilities'][code]),subset)
        options.append((key,path))
    return min(options,key=lambda item:item[0])[1]


class OraclePolicy:
    name='A9'
    def __init__(self,engine,plan): self.engine=engine;self.plan=tuple(plan)
    def decide(self,state,seed,step):
        return {'current':self.engine.evaluate(state),'candidates':[],
            'action':self.plan[step] if step<len(self.plan) else None,
            'stop_reason':None if step<len(self.plan) else 'oracle_plan_complete',
            'privileged_reference':True}
