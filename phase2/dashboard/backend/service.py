"""Read-only artifacts and development-only live inference."""
from functools import lru_cache
from pathlib import Path
import gzip
import hashlib
import json
import sys

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from phase2.src.foundation import FEATURES
from phase2.src.corruption import apply_combined, fit_feature_statistics
from phase2.src.conformal import ConformalPredictor
from phase2.src.acquisition import (AcquisitionEngine, MeasurementEnvironment, OrdinaryPolicy,
    StopRules, SOIL, clean_json, run_episode, canonical_trace)
from phase2.experiments.e07_acquisition import schedule, initial_mask, get_engine, run_one

ROOT = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parents[3]))
P2 = ROOT / 'phase2'
FINAL = P2 / 'results/final'
MODELS = ['M4_GNB_marginal', 'M7_full_marginal', 'M8_noise_aware']
TABS = ['Overview', 'Project Walkthrough', 'Crop Explorer', 'Acquisition Simulator', 'Experiments']


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


@lru_cache(maxsize=1)
def resources():
    packaged = P2 / 'dashboard/artifacts'
    models = joblib.load(P2 / 'results/gaussian/fitted_models.joblib')
    if (packaged / 'development.csv').exists():
        dev = pd.read_csv(packaged / 'development.csv', index_col='row_id')
        fit = pd.read_csv(packaged / 'fitting.csv', index_col='row_id')
    else:
        from phase2.experiments.e05_conformal import load_permitted_data
        fit, dev, _, _ = load_permitted_data(P2)
    scales = np.array(read_json(P2 / 'results/acquisition/noise_scales.json'))
    cfg = read_json(P2 / 'results/acquisition/resolved_config.json')
    return models, fit, dev, scales, cfg


def check_row(row_id):
    if row_id not in resources()[2].index:
        raise ValueError('Live inference accepts development records only')


def metadata():
    models, _, dev, _, cfg = resources()
    return {'tabs': TABS, 'models': MODELS, 'features': FEATURES,
        'classes': list(models[MODELS[0]].classes_), 'records': [int(x) for x in dev.index],
        'cost_schedules': cfg['cost_schedules'], 'completion': read_json(FINAL / 'completion.json'),
        'live_stage': 'provisional', 'live_partition': 'development',
        'freeze_sha256': (FINAL / 'freeze_manifest.sha256').read_text().strip()}


def tables():
    return {name: clean_json(pd.read_csv(FINAL / file).to_dict('records')) for name, file in {
        'A': 'Table_A_robust_classification.csv', 'B': 'Table_B_conformal_reliability.csv',
        'C': 'Table_C_adaptive_acquisition.csv'}.items()}


def infer(row_id, model_id, observed, missing_rate=0., noise=0., shift=None,
          mechanism='MCAR', seed=42, target=90, method='global'):
    check_row(row_id)
    if model_id not in MODELS or method not in ['global', 'mondrian']:
        raise ValueError('Unknown model or conformal method')
    if target not in [80, 90, 95, 99] or not set(observed) <= set(FEATURES):
        raise ValueError('Unknown coverage or observed feature')
    if not 0 <= noise <= .5 or not 0 <= missing_rate <= 1:
        raise ValueError('Corruption controls out of bounds')
    models, fit, dev, _, _ = resources()
    frame = dev.loc[[row_id], FEATURES]
    result = apply_combined(frame, fit_feature_statistics(fit[FEATURES]), seed, [row_id],
        shift_id=shift, noise_multiplier=noise, missing_rate=missing_rate, mechanism=mechanism)
    mask = result.observation_mask.to_numpy() & np.array([f in observed for f in FEATURES])[None, :]
    x = result.observed.to_numpy().copy(); x[~mask] = np.nan
    variance = result.assumed_noise_variance.to_numpy()
    with threadpool_limits(limits=1):
        p = models[model_id].predict_proba(x, mask, variance if model_id == MODELS[2] else None)
    # Live controls do not fit thresholds or touch final artifacts. Clean development
    # threshold mismatch is intentionally explicit under arbitrary user corruption.
    filename = f'{model_id}_clean_unscaled_{"split" if method == "global" else "mondrian"}_{target}.json'
    cp = ConformalPredictor.load(P2 / 'results/conformal/provisional' / filename)
    selected = cp.predict_sets(p, mask, classes=models[model_id].classes_)[0]
    classes = np.array(cp.classes)
    q = cp.thresholds_for(1, mask)[0]
    return clean_json({'row_id': row_id, 'stage': 'provisional', 'partition': 'development',
        'probabilities': dict(zip(cp.classes, p[0])), 'prediction': str(classes[p.argmax()]),
        'set': classes[selected].tolist(), 'set_size': int(selected.sum()),
        'abstain': int(selected.sum()) != 1, 'threshold': q,
        'threshold_id': filename, 'thresholds': cp.thresholds, 'provenance': cp.provenance,
        'values': x[0], 'mask': mask[0], 'score': 1-p[0], 'true_label_evaluation_only': dev.loc[row_id, 'label'],
        'calibration_condition': 'clean development; user masks/noise/shifts may be mismatched',
        'corruption': result.metadata})


def episode(row_id, policy='A8', model_id='M8_noise_aware', method='global', target=90,
            cost_name='B', budget=7, scenario='noisy', mask_name='weather', seed=42):
    check_row(row_id)
    if model_id not in MODELS or policy not in [f'A{i}' for i in range(9)]:
        raise ValueError('Only ordinary deployable policies A0-A8 are available live')
    if method not in ['global', 'mondrian'] or target not in [90, 95] or scenario not in ['clean', 'noisy']:
        raise ValueError('Unknown provisional acquisition configuration')
    models, _, dev, scales, cfg = resources()
    if cost_name not in cfg['cost_schedules'] or budget not in cfg['cost_schedules'][cost_name]['budgets']:
        raise ValueError('Select a declared cost schedule and budget')
    spec = cfg['scenarios'][scenario]
    book = schedule(cfg, cost_name)
    env = MeasurementEnvironment(dev.loc[row_id, FEATURES].to_numpy(float), initial_mask(mask_name),
        book, budget, seed, initial_variance=np.square(scales*spec['initial_noise']),
        future_variance=np.square(scales*spec['future_noise']))
    cp_id = f'{model_id}_{method}_{target}_{scenario}'
    cp = ConformalPredictor.load(P2 / f'results/acquisition/provisional/{cp_id}.json')
    engine = AcquisitionEngine(models[model_id], cp, model_id, cp_id, model_id == MODELS[2], 23)
    plan = ()
    if policy == 'A0':
        cost, path = book.route(env.public_state().mask, SOIL)
        plan = path if cost <= budget else ()
    elif policy == 'A5':
        choices = read_json(P2 / 'results/acquisition/static_choices.json')
        key = f'{scenario}|{model_id}|{method}|{target/100}|{cost_name}|{budget}'
        _, plan = book.route(env.public_state().mask, choices[key]['subset'])
    ordinary = OrdinaryPolicy(policy, engine, 100, StopRules(.8, False), plan=plan)
    with threadpool_limits(limits=1):
        trace = run_episode(env, ordinary, seed, {'row_id': row_id, 'scenario': scenario,
            'model': model_id, 'method': method, 'cost_schedule': cost_name, 'budget': budget,
            'source_record_role': 'development', 'live': True, 'initial_mask_name': mask_name})
    return {'trace': trace, 'canonical_sha256': hashlib.sha256(canonical_trace(trace).encode()).hexdigest(),
        'stage': 'provisional', 'evaluation_only': {'true_label': dev.loc[row_id, 'label'],
        'correct': trace['terminal_prediction'] == dev.loc[row_id, 'label']}}


@lru_cache(maxsize=1)
def replay_catalog():
    bundled = P2 / 'dashboard/artifacts/research_replays.json'
    if bundled.exists():
        return read_json(bundled)
    chosen = {}
    with gzip.open(P2 / 'results/acquisition/pilot_traces.jsonl.gz', 'rt') as handle:
        for line in handle:
            trace = json.loads(line)
            key = trace['metadata']['scenario'] + '_' + trace['policy']
            if trace['policy'] in ['A0', 'A1', 'A6', 'A8'] and key not in chosen:
                if trace['policy'] not in ['A0', 'A1'] and trace['purchased_measurements'] == 0:
                    continue
                chosen[key] = trace
            if len(chosen) == 8: break
    return chosen


def replay_verify(key):
    saved = replay_catalog()[key]
    m = saved['metadata']
    models, _, dev, scales, cfg = resources()
    choices = read_json(P2 / 'results/acquisition/static_choices.json')
    confidence = read_json(P2 / 'results/acquisition/confidence_selection.json')
    # In packaged builds e07.get_engine resolves P2 at its source location; construct
    # our engine explicitly from packaged threshold paths instead.
    cp_id = f"{m['model']}_{m['method']}_{int(m['target']*100)}_{m['scenario']}"
    cp = ConformalPredictor.load(P2 / f'results/acquisition/provisional/{cp_id}.json')
    engine = AcquisitionEngine(models[m['model']], cp, m['model'], cp_id, m['model'] == MODELS[2], 23)
    with threadpool_limits(limits=1):
        generated = run_one(dev, m['row_id'], engine, saved['policy'], cfg, {}, m['scenario'],
            m['cost_schedule'], m['budget'], scales, choices, confidence,
            role=m['role'], mask_name=m['initial_mask_name'], physical_spec=m['physical_spec'])
    generated['metadata'] = saved['metadata']
    equal = canonical_trace(saved) == canonical_trace(generated)
    return {'matches': equal, 'canonical_sha256': hashlib.sha256(canonical_trace(generated).encode()).hexdigest()}


def audit():
    bundle = P2 / 'dashboard/artifacts/bundle_integrity.json'
    if getattr(sys, 'frozen', False):
        hashes = read_json(bundle)['hashes']
        for relative, expected in hashes.items():
            if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
                raise ValueError('Packaged artifact mismatch: ' + relative)
        status = {'mode': 'packaged copy', 'verified_artifacts': len(hashes)}
    else:
        from phase2.src.final_evaluation import verify_freeze
        manifest = verify_freeze(FINAL / 'freeze_manifest.json', ROOT)
        status = {'mode': 'workspace frozen originals', 'verified_artifacts': len(manifest['hashes'])}
    return {**status, 'freeze': (FINAL / 'freeze_manifest.sha256').read_text().strip(),
        'verification': read_json(FINAL / 'verification.json'),
        'live_data': '242 development rows only; no live final calibration or test access',
        'model': {'classes': metadata()['classes'], 'features': FEATURES, 'shrinkage': .5},
        'limitations': ['Historical Phase 1 benchmark test inspection', 'Fixed stratified class quotas',
            'Repeated synthetic corruption is not independent farm sampling',
            'Intervals conditional on fitted thresholds; no calibration-sample bootstrap',
            'No per-farm, arbitrary-shift, real-cost or satellite validation']}
