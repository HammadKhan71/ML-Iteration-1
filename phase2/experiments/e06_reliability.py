"""E5: exploratory fixed-split development reliability; CPU only."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits

from phase2.src.conformal import (ConformalPredictor, TemperatureScaler, observation_groups,
                                 reliability_metrics, GROUPS)
from phase2.src.corruption import (FEATURES, no_corruption, apply_mcar, apply_mar, apply_mnar,
    apply_structured_mask, apply_noise, apply_combined, apply_climate_shift,
    fit_feature_statistics, fit_noise_scales)
from phase2.src.gaussian import MarginalGaussianClassifier
from phase2.src.foundation import write_json
from phase2.experiments.e05_conformal import P2, load_permitted_data
from phase2.experiments.e04_robustness import _predict_proba

KEY = ['scenario','model','scaling','method','target']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_split(dev, seed):
    cal, ev = train_test_split(dev.index.to_numpy(), test_size=121,
                              stratify=dev.label, random_state=seed)
    if len(cal) != 121 or len(ev) != 121 or set(cal) & set(ev):
        raise ValueError('Invalid development split')
    return {'calibration': cal.tolist(), 'evaluation': ev.tolist()}


def protocol(cfg):
    matched = [{'scenario': f'{name}__{name}', 'calibration': name,
                'evaluation': name, 'matched': True} for name in cfg['conditions']]
    return matched + [{'scenario': f'{a}__{b}', 'calibration': a, 'evaluation': b,
                       'matched': False} for a, b in cfg['mismatches']]


def corrupt(frame, ids, spec, seed, stats, scales):
    x = frame[FEATURES].reset_index(drop=True)
    kind = spec['kind']
    if kind == 'clean': return no_corruption(x, ids)
    if kind == 'MCAR': return apply_mcar(x, spec['rate'], seed, ids, fit_scales=scales)
    if kind in {'MAR','MNAR'}:
        return {'MAR': apply_mar, 'MNAR': apply_mnar}[kind](x,spec['rate'],seed,ids,fit_stats=stats)
    if kind == 'structured': return apply_structured_mask(x,spec['mask'],ids)
    if kind == 'noise': return apply_noise(x,scales,spec['noise'],seed,ids)
    if kind == 'shift': return apply_climate_shift(x,spec['shift'],ids)
    if kind == 'combined':
        return apply_combined(x,stats,seed,ids,shift_id=spec.get('shift'),
                              noise_multiplier=spec['noise'],missing_rate=spec['rate'])
    raise ValueError('Unknown corruption')


def observation_hash(result):
    h = hashlib.sha256(result.observed.to_numpy(dtype=np.float64).tobytes())
    h.update(result.observation_mask.to_numpy(dtype=np.uint8).tobytes())
    h.update(result.assumed_noise_variance.to_numpy(dtype=np.float64).tobytes())
    return h.hexdigest()


def verify_previous(models):
    meta = json.loads((P2/'results/gaussian/model_config.json').read_text())
    if meta['feature_order'] != FEATURES or meta['selected_shrinkage'] != .5:
        raise ValueError('Gaussian metadata changed')
    for model in models.values():
        if list(model.classes_) != meta['class_order']:
            raise ValueError('Class ordering changed')
    roles = json.loads((P2/'results/conformal/development_roles.json').read_text())['roles']
    paths = list((P2/'results/conformal/provisional').glob('*.json'))
    if len(paths) != 384:
        raise ValueError('Prompt 05 artifact count changed')
    for path in paths:
        cp = ConformalPredictor.load(path)
        if cp.classes != meta['class_order'] or cp.provenance['partition'] != 'development':
            raise ValueError('Prompt 05 provenance mismatch')
        if cp.provenance['row_ids'] != roles['threshold']:
            raise ValueError('Prompt 05 threshold rows changed')
    return meta['class_order'], {str(p.relative_to(P2)):sha(p) for p in paths}


def fit_temperatures(fit, cfg, classes, out):
    """Clean OOF probabilities, no development or final labels. Hyperparameters fixed."""
    folds = StratifiedKFold(3, shuffle=True, random_state=cfg['temperature_seed'])
    oof = {m:np.zeros((len(fit),len(classes))) for m in cfg['models']}
    fold_log = []
    for fold, (tr, va) in enumerate(folds.split(fit[FEATURES],fit.label)):
        fold_log.append({'fold':fold,'train_rows':fit.index[tr].tolist(),
                         'validation_rows':fit.index[va].tolist()})
        diagonal = MarginalGaussianClassifier('diag',shrinkage=1).fit(fit[FEATURES].iloc[tr],fit.label.iloc[tr])
        full = MarginalGaussianClassifier('full',shrinkage=.5).fit(fit[FEATURES].iloc[tr],fit.label.iloc[tr])
        for model_id in cfg['models']:
            model = diagonal if model_id.startswith('M4') else full
            if list(model.classes_) != classes: raise ValueError('OOF class mismatch')
            oof[model_id][va] = model.predict_proba(fit[FEATURES].iloc[va])
    scalers, metadata = {}, []
    for model_id, p in oof.items():
        scaler = TemperatureScaler().fit(p,fit.label.to_numpy(),classes,partition='fit_oof')
        scalers[model_id] = scaler
        metadata.append({'model':model_id,'temperature':scaler.temperature,
                         'partition':'fit_oof','condition':'clean','rows':fit.index.tolist()})
    np.savez_compressed(out/'temperature_oof.npz', **oof)
    write_json(out/'temperature_metadata.json',{'models':metadata,'folds':fold_log})
    return scalers


def seed_inputs(dev, split, cfg, seed, stats, scales):
    results = {}
    for j, (condition,spec) in enumerate(cfg['conditions'].items()):
        for role, ids in split.items():
            # Separate streams for calibration/evaluation, stable across all methods.
            stream = seed*100000 + j*100 + (0 if role == 'calibration' else 50)
            results[(role,condition)] = corrupt(dev.loc[ids],ids,spec,stream,stats,scales)
    return results


def outcome_frame(sets, p, labels, ids, mask, classes):
    y = pd.Categorical(labels,categories=classes).codes
    if (y < 0).any(): raise ValueError('Unknown evaluation label')
    sizes = sets.sum(1)
    bitweights = np.left_shift(np.uint32(1),np.arange(len(classes),dtype=np.uint32))
    bits = (sets*bitweights).sum(1).astype(np.uint32)
    return pd.DataFrame({'row_id':ids,'true_label':labels,'top_label':np.asarray(classes)[p.argmax(1)],
        'covered':sets[np.arange(len(y)),y].astype(int),'set_size':sizes,
        'empty':(sizes==0).astype(int),'singleton':(sizes==1).astype(int),
        'singleton_correct':((sizes==1)&sets[np.arange(len(y)),y]).astype(int),
        'full':(sizes==len(classes)).astype(int),'abstain':(sizes!=1).astype(int),
        'group':observation_groups(mask),'set_bits':bits,
        'prediction_set':[json.dumps(np.asarray(classes)[row].tolist()) for row in sets],
        'prob_true':p[np.arange(len(y)),y], 'confidence':p.max(1)})


def run_seed(seed, dev, split, models, scalers, cfg, classes, stats, scales, out):
    start = time.perf_counter()
    inputs = seed_inputs(dev,split,cfg,seed,stats,scales)
    probabilities, times, input_rows = {}, {}, []
    for (role,condition), result in inputs.items():
        hashes = observation_hash(result)
        data = result.observed.copy()
        data['row_id']=split[role]; data['condition']=condition; data['role']=role
        data['observation_hash']=hashes
        for f in FEATURES: data['assumed_variance_'+f]=result.assumed_noise_variance[f]
        input_rows.append(data)
        for model_id, model in models.items():
            t = time.perf_counter()
            p = _predict_proba(model_id,model,result)
            times[(role,condition,model_id)] = time.perf_counter()-t
            probabilities[(role,condition,model_id,'unscaled')] = p
            probabilities[(role,condition,model_id,'temperature')] = scalers[model_id].transform(p,classes=classes)
    pd.concat(input_rows).to_csv(out/f'inputs_seed{seed}.csv.gz',index=False,compression='gzip')
    np.savez_compressed(out/f'posteriors_seed{seed}.npz',
        **{'|'.join(k):v for k,v in probabilities.items()})
    rows, metrics, groups, per_class, bins, thresholds = [], [], [], [], [], []
    cp_cache = {}
    for condition in protocol(cfg):
        a,b = condition['calibration'],condition['evaluation']
        cal_mask = inputs[('calibration',a)].observation_mask.to_numpy()
        ev_mask = inputs[('evaluation',b)].observation_mask.to_numpy()
        for model_id in models:
            for scaling in ['unscaled','temperature']:
                pc = probabilities[('calibration',a,model_id,scaling)]
                pe = probabilities[('evaluation',b,model_id,scaling)]
                for target in cfg['coverage_targets']:
                    for method in ['global','mondrian']:
                        cachekey = (a,model_id,scaling,target,method)
                        artifact = f'{seed}|{a}|{model_id}|{scaling}|{target}|{method}'
                        if cachekey not in cp_cache:
                            cp = ConformalPredictor(classes,round(1-target,2),method=='mondrian',cfg['min_support'])
                            cp.fit(pc,dev.loc[split['calibration'],'label'],cal_mask,
                                provenance={'row_ids':split['calibration'],'condition':a,'seed':seed,
                                    'model':model_id,'scaling':scaling,'observation_hash':observation_hash(inputs[('calibration',a)])})
                            cp_cache[cachekey]=cp
                            for group,v in cp.thresholds.items():
                                thresholds.append({'threshold_id':artifact,'group':group,**v,
                                    'threshold':None if np.isinf(v['threshold']) else v['threshold'],
                                    'provenance':cp.provenance,'stage':'provisional'})
                            if seed==42 and a=='weather' and scaling=='unscaled' and target==.9:
                                cp.save(out/'provisional'/f'{model_id}_{method}_weather_90.json')
                        cp=cp_cache[cachekey]
                        t=time.perf_counter()
                        sets=cp.predict_sets(pe,ev_mask,classes=classes)
                        set_runtime=time.perf_counter()-t
                        common={'seed':seed,**condition,'model':model_id,'scaling':scaling,
                            'method':method,'target':target,'threshold_id':artifact,
                            'evaluation_hash':observation_hash(inputs[('evaluation',b)])}
                        frame=outcome_frame(sets,pe,dev.loc[split['evaluation'],'label'].to_numpy(),
                                            split['evaluation'],ev_mask,classes)
                        for key,value in common.items(): frame[key]=value
                        frame['threshold']=cp.thresholds_for(len(pe),ev_mask)
                        frame['fallback']=[cp.thresholds[g if method=='mondrian' else 'all']['fallback'] or 'none'
                                           for g in frame.group]
                        rows.append(frame)
                        metric=reliability_metrics(pe,dev.loc[split['evaluation'],'label'],sets,classes,ev_mask,target)
                        for group, values in metric.pop('observation_groups').items():
                            selected=frame.group==group
                            group_cal=int((observation_groups(cal_mask)==group).sum())
                            threshold=cp.thresholds[group if method=='mondrian' else 'all']
                            groups.append({**common,'group':group,**values,'calibration_group_support':group_cal,
                                'threshold_support':threshold['support'],'rank':threshold['rank'],
                                'threshold':None if np.isinf(threshold['threshold']) else threshold['threshold'],
                                'fallback':threshold['fallback'] or 'none',
                                'mean_set_size':float(frame.loc[selected,'set_size'].mean()) if selected.any() else None,
                                **{k+'_rate':float(frame.loc[selected,k].mean()) if selected.any() else None
                                   for k in ['singleton','empty','full']}})
                        for cls,values in metric.pop('per_class').items(): per_class.append({**common,'class':cls,**values})
                        for bin_data in metric.pop('ece_bins'): bins.append({**common,**bin_data})
                        metrics.append({**common,**metric,'posterior_seconds':times[('evaluation',b,model_id)],
                                        'set_prediction_seconds':set_runtime,'posterior_reused':True})
    pd.concat(rows,ignore_index=True).to_csv(out/f'outcomes_seed{seed}.csv.gz',index=False,compression='gzip')
    for name,data in [('metrics',metrics),('groups',groups),('classes',per_class),('probability_bins',bins)]:
        pd.DataFrame(data).to_csv(out/f'{name}_seed{seed}.csv',index=False)
    write_json(out/f'thresholds_seed{seed}.json',thresholds)
    elapsed=time.perf_counter()-start
    write_json(out/f'profile_seed{seed}.json',{'elapsed_seconds':elapsed,'outcome_rows':sum(len(r) for r in rows),
        'posterior_calls':len(times),'posterior_seconds':sum(times.values()),'metric_rows':len(metrics)})
    print(f'E5 seed {seed}: {len(metrics)} metric rows; {elapsed:.1f}s',flush=True)


def validate_seed(out,seed,split,classes):
    frame=pd.read_csv(out/f'outcomes_seed{seed}.csv.gz')
    if set(frame.row_id)!=set(split['evaluation']) or frame.seed.nunique()!=1 or frame.seed.iloc[0]!=seed:
        raise ValueError('Outcome rows escaped permitted evaluation partition')
    if not (frame.groupby(KEY+['seed']).size()==len(split['evaluation'])).all():
        raise ValueError('Evaluation support mismatch')
    if frame.groupby(['scenario','seed']).evaluation_hash.nunique().max()!=1:
        raise ValueError('Evaluation inputs differ across methods')
    if frame.duplicated(KEY+['seed','row_id']).any(): raise ValueError('Duplicated evaluation row')
    thresholds=json.loads((out/f'thresholds_seed{seed}.json').read_text())
    for value in thresholds:
        if value['stage']!='provisional' or value['provenance']['row_ids']!=split['calibration']:
            raise ValueError('Threshold provenance mismatch')
        if value['provenance']['seed']!=seed or value['support']>len(split['calibration']):
            raise ValueError('Calibration observations were pooled or mislabeled')
    if not set(frame.threshold_id)<=set(t['threshold_id'] for t in thresholds):
        raise ValueError('Missing threshold provenance')
    bits=frame.set_bits.to_numpy(dtype=np.uint32)
    codes=pd.Categorical(frame.true_label,categories=classes).codes
    if (codes<0).any(): raise ValueError('Unknown outcome label')
    covered=((bits>>codes)&1).astype(int)
    if not np.array_equal(covered,frame.covered): raise ValueError('Incorrect coverage numerator')
    if not np.array_equal([int(b).bit_count() for b in bits],frame.set_size):
        raise ValueError('Prediction sets do not match their cardinalities')
    metrics=pd.read_csv(out/f'metrics_seed{seed}.csv')
    actual=frame.groupby(KEY).agg(coverage=('covered','mean'),mean_set_size=('set_size','mean')).sort_index()
    reported=metrics.set_index(KEY)[['coverage','mean_set_size']].sort_index()
    if not np.allclose(actual,reported): raise ValueError('Metric aggregation mismatch')
    return {'seed':seed,'outcome_rows':len(frame),'metric_rows':len(metrics),
            'provenance_and_aggregation_verified':True}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['smoke','full','analyze'],default='smoke')
    args=parser.parse_args()
    cfg=yaml.safe_load((P2/'configs/reliability.yaml').read_text())
    out=P2/'results/reliability';out.mkdir(parents=True,exist_ok=True)
    fit,dev,parts,digest=load_permitted_data()
    models=joblib.load(P2/'results/gaussian/fitted_models.joblib')
    classes,previous=verify_previous(models)
    models={k:models[k] for k in cfg['models']}
    split=make_split(dev,cfg['split_seed'])
    if set(sum(split.values(),[])) != set(parts['policy']): raise ValueError('Split escaped development')
    registry={'config':cfg,'protocol':protocol(cfg),'split':split,'dataset_sha256':digest,
        'class_order':classes,'previous_provisional_artifact_hashes':previous,
        'source_hashes':{str(p.relative_to(P2)):sha(p) for p in [P2/'src/conformal.py',P2/'src/gaussian.py',
            P2/'src/corruption.py',P2/'experiments/e06_reliability.py',P2/'experiments/e06_analysis.py',P2/'data/splits/foundation.json',
            P2/'results/gaussian/fitted_models.joblib']},
        'final_calibration_used':False,'locked_test_used':False,'development_reused':True,
        'temperature_fit_partition':'fit_oof','hardware':platform.platform(),
        'assumptions':'Matched corruption procedure only; fixed class quotas do not establish exchangeability. Mismatches have no standard coverage guarantee.',
        'analysis':'Conditional evaluation-row cluster bootstrap; no calibration-row resampling; descriptive multiple comparisons.'}
    path=out/'experiment_registry.json'
    if path.exists():
        old=json.loads(path.read_text())
        if old['config']!=cfg or old['split']!=split:
            raise ValueError('Predeclared protocol changed; use a new experiment directory')
    write_json(path,registry)
    write_json(out/'split.json',split)
    with threadpool_limits(limits=1):
        if args.stage!='analyze':
            scalers=fit_temperatures(fit,cfg,classes,out)
            stats,scales=fit_feature_statistics(fit[FEATURES]),fit_noise_scales(fit[FEATURES])
            seeds=cfg['smoke_seeds'] if args.stage=='smoke' else cfg['seeds']
            for seed in seeds:
                if (out/f'profile_seed{seed}.json').exists():
                    validate_seed(out,seed,split,classes)
                    print(f'Keeping completed seed {seed}',flush=True)
                    continue
                run_seed(seed,dev,split,models,scalers,cfg,classes,stats,scales,out)
                validate_seed(out,seed,split,classes)
        if args.stage in {'full','analyze'}:
            from phase2.experiments.e06_analysis import analyze
            analyze(out,cfg,classes)


if __name__=='__main__': main()
