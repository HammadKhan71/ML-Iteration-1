"""Prompt 05 limited smoke examples; no E5 reliability study or final calibration."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from phase2.src.conformal import ConformalPredictor, TemperatureScaler, reliability_metrics, quantile
from phase2.src.corruption import (FEATURES, apply_mcar, apply_noise, apply_structured_mask,
                                  apply_combined, fit_feature_statistics, fit_noise_scales)
from phase2.src.foundation import write_json
from phase2.experiments.e04_robustness import _predict_proba

ROOT = Path(__file__).resolve().parents[2]
P2 = ROOT/'phase2'


def load_permitted_data(p2=P2):
    """Hash source bytes; parse only authorized fit/development rows into frames."""
    audit = json.loads((p2.parent/'outputs/data_audit.json').read_text())
    source = p2/'data/Crop_recommendation.csv'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != audit['sha256']:
        raise ValueError('Dataset checksum mismatch')
    split = json.loads((p2/'data/splits/foundation.json').read_text())['partitions']
    if {k: len(v) for k, v in split.items()} != dict(fit=990, policy=242, calibration=528, test=440):
        raise ValueError('Partition sizes changed')
    joined = sum(split.values(), [])
    if sorted(joined) != list(range(2200)):
        raise ValueError('Partitions must be disjoint and exhaustive')
    def read_rows(ids):
        keep = set(ids)
        frame = pd.read_csv(source, skiprows=lambda line: line > 0 and line-1 not in keep)
        if list(frame.columns) != FEATURES+['label']:
            raise ValueError('Schema mismatch')
        frame.index = sorted(ids)
        return frame.loc[ids].copy()
    return read_rows(split['fit']), read_rows(split['policy']), split, digest


def development_roles(ids, seed):
    ordered = np.random.default_rng(seed).permutation(ids)
    return dict(temperature=ordered[:44].tolist(), threshold=ordered[44:154].tolist(),
                smoke=ordered[154:].tolist())


def scenarios(frame, ids, stats, scales, seed):
    x = frame[FEATURES].reset_index(drop=True)
    return {
        'clean': apply_structured_mask(x, 'S1_all', ids),
        'MCAR30': apply_mcar(x, .3, seed, ids, fit_scales=scales),
        'weather_only': apply_structured_mask(x, 'S2_weather_only', ids),
        'none': apply_structured_mask(x, 'S8_no_measurements', ids),
        'noise20': apply_noise(x, scales, .2, seed+1, ids),
        'combined': apply_combined(x, stats, seed+2, ids, noise_multiplier=.1,
                                   missing_rate=.2, mechanism='MCAR'),
    }


def main():
    cfg = yaml.safe_load((P2/'configs/conformal.yaml').read_text())
    out = P2/'results/conformal'
    out.mkdir(parents=True, exist_ok=True)
    numerical_verification(out)
    fit, dev, partitions, digest = load_permitted_data()
    roles = development_roles(partitions['policy'], cfg['seed'])
    meta = json.loads((P2/'results/gaussian/model_config.json').read_text())
    classes = meta['class_order']
    models = joblib.load(P2/'results/gaussian/fitted_models.joblib')
    if meta['selected_shrinkage'] != .5 or meta['feature_order'] != FEATURES:
        raise ValueError('Model metadata changed')
    for model in models.values():
        if list(model.classes_) != classes:
            raise ValueError('Model class ordering mismatch')
    stats, scales = fit_feature_statistics(fit[FEATURES]), fit_noise_scales(fit[FEATURES])
    generated = {role: scenarios(dev.loc[ids], ids, stats, scales, cfg['seed']+i*100)
                 for i, (role, ids) in enumerate(roles.items())}
    write_json(out/'development_roles.json', {'roles': roles, 'source_sha256': digest,
        'final_calibration_or_test_used': False, 'development_previously_examined': True})
    write_json(out/'resolved_config.json', cfg)
    records, metrics, supports, temperatures = [], [], [], []
    # Thresholds are scenario specific smoke artifacts, never final policy calibration.
    for model_id in ['M4_GNB_marginal', 'M7_full_marginal', 'M8_noise_aware', 'M2_EGNB_median']:
        model = models[model_id]
        for scenario in cfg['scenarios']:
            probs = {role: _predict_proba(model_id, model, generated[role][scenario]) for role in roles}
            scaler = TemperatureScaler().fit(probs['temperature'], dev.loc[roles['temperature'], 'label'], classes)
            temperatures.append({'model': model_id, 'scenario': scenario, 'temperature': scaler.temperature,
                                 'partition': scaler.partition, 'row_ids': roles['temperature']})
            for scaling in ['unscaled', 'temperature']:
                p = probs if scaling == 'unscaled' else {r: scaler.transform(v, classes=classes) for r, v in probs.items()}
                for coverage in cfg['coverage_targets']:
                    for mondrian in [False, True]:
                        method = 'mondrian' if mondrian else 'split'
                        cp = ConformalPredictor(classes, float(round(1-coverage, 2)), mondrian,
                                                cfg['mondrian_min_support'])
                        cp.fit(p['threshold'], dev.loc[roles['threshold'], 'label'],
                               generated['threshold'][scenario].observation_mask.to_numpy(),
                               provenance={'row_ids': roles['threshold'], 'model': model_id,
                                           'scenario': scenario, 'scaling': scaling})
                        name = f'{model_id}_{scenario}_{scaling}_{method}_{int(coverage*100)}'
                        cp.save(out/'provisional'/f'{name}.json')
                        mask = generated['smoke'][scenario].observation_mask.to_numpy()
                        sets = cp.predict_sets(p['smoke'], mask, classes=classes)
                        reloaded = ConformalPredictor.load(out/'provisional'/f'{name}.json')
                        if not np.array_equal(sets, reloaded.predict_sets(p['smoke'], mask, classes=classes)):
                            raise AssertionError('Serialization parity failed')
                        result = reliability_metrics(p['smoke'], dev.loc[roles['smoke'], 'label'], sets,
                                                     classes, mask, coverage)
                        metrics.append({'artifact': name, 'model': model_id, 'scenario': scenario,
                                        'method': method, 'scaling': scaling, 'coverage_target': coverage, **result})
                        supports.extend({'artifact': name, 'group': g, **v,
                                         'threshold': None if np.isinf(v['threshold']) else v['threshold']}
                                        for g, v in cp.thresholds.items())
                        for i, row_id in enumerate(roles['smoke']):
                            records.append({'artifact': name, 'row_id': row_id, 'true_label': dev.loc[row_id, 'label'],
                                'labels': json.dumps(np.asarray(classes)[sets[i]].tolist()), 'set_size': int(sets[i].sum())})
    pd.DataFrame(records).to_csv(out/'development_smoke_sets.csv', index=False)
    pd.DataFrame(records).groupby('artifact').head(2).to_csv(out/'example_sets.csv', index=False)
    write_json(out/'development_smoke_metrics.json', metrics)
    write_json(out/'group_support.json', supports)
    write_json(out/'temperature_metadata.json', temperatures)
    write_json(out/'verification.json', {'status': 'complete', 'threshold_artifacts': len(metrics),
        'smoke_rows_per_artifact': 88, 'final_calibration_or_test_used': False,
        'serialization_parity': True, 'class_order': classes,
        'scope': 'Provisional debugging examples only; Prompt 06 not run'})
    print(json.dumps({'status': 'complete', 'artifacts': len(metrics), 'prediction_sets': len(records)}))


def numerical_verification(out):
    ranks = {}
    for alpha, expected in [(.2,424), (.1,477), (.05,503), (.01,524)]:
        threshold, rank = quantile(np.arange(528)/528, alpha)
        assert rank == expected
        ranks[str(alpha)] = {'rank': rank, 'threshold': threshold, 'synthetic_rows': 528}
    result = reliability_metrics([[.8,.2],[.4,.6],[.3,.7],[.5,.5]],
        ['a','a','b','b'], np.array([[1,0],[0,1],[0,0],[1,1]],bool),
        ['a','b'], np.ones((4,7),bool))
    assert result['coverage'] == .5 and abs(result['brier_multiclass_sum']-.37) < 1e-12
    assert abs(result['ece']-.4) < 1e-12
    write_json(out/'numerical_verification.json', {'status': 'passed', 'synthetic_quantiles': ranks,
        'coverage': .5, 'brier_multiclass_sum': .37, 'ece': .4,
        'scope': 'Analytical fixtures; no final calibration data'})
    write_json(out/'reliability_metric_fixture.json', result)


if __name__ == '__main__':
    main()
