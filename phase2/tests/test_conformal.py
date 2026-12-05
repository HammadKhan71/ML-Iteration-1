import json
import numpy as np
import pytest

from phase2.src.conformal import (ConformalPredictor, TemperatureScaler, scores, quantile,
    corrected_rank, observation_groups, reliability_metrics)
from phase2.src.gaussian import MarginalGaussianClassifier
from phase2.experiments.e05_conformal import development_roles, load_permitted_data


CLASSES = ['rice', 'jute']


def test_scores_and_mapping():
    p = np.array([[.8, .2], [.3, .7]])
    np.testing.assert_allclose(scores(p, CLASSES), [[.2, .8], [.7, .3]])
    np.testing.assert_allclose(scores(p, CLASSES, ['rice', 'jute']), [.2, .3])
    with pytest.raises(ValueError):
        scores(p, CLASSES, ['wheat', 'rice'])


@pytest.mark.parametrize('alpha,rank', [(.2,424), (.1,477), (.05,503), (.01,524)])
def test_ranks_528_synthetic(alpha, rank):
    s = np.arange(528)/528
    q, k = quantile(s, alpha)
    assert k == rank
    assert q == s[rank-1]


def test_integer_boundary_and_rank_exceeds_support():
    assert corrected_rank(9, .7) == 3
    assert quantile([.2, .5], .01) == (float('inf'), 3)
    cp = ConformalPredictor(CLASSES, .01).fit([[.8,.2]], ['rice'])
    assert cp.predict_sets([[1,0]]).all()


def test_ties_and_all_set_types():
    cp = ConformalPredictor(['a','b','c'], .5).fit([[.75,.125,.125]], ['a'])
    assert cp.predict_sets([[.75,.125,.125]]).tolist() == [[True,False,False]]
    assert cp.predict_sets([[.34,.33,.33]]).sum() == 0
    cp.thresholds['all']['threshold'] = .75
    assert cp.predict_sets([[.5,.3,.2]]).sum() == 2
    cp.thresholds['all']['threshold'] = float('inf')
    assert cp.predict_sets([[1,0,0]]).sum() == 3
    assert cp.set_sizes([[1,0,0],[0,1,0]]).tolist() == [3,3]


@pytest.mark.parametrize('p', [[[.8,.3]], [[np.nan,.5]], [[np.inf,0]], [[-.1,1.1]], [[.5,.4]], [[1]], [.5,.5]])
def test_invalid_probabilities(p):
    with pytest.raises(ValueError):
        scores(p, CLASSES)


def test_observation_groups_and_invalid_masks():
    mask = np.arange(7)[None,:] < np.arange(8)[:,None]
    assert observation_groups(mask).tolist() == ['G1']*3+['G2']*2+['G3']*3
    with pytest.raises(ValueError): observation_groups(mask.astype(int))
    with pytest.raises(ValueError): observation_groups(np.ones((3,6),bool))


def test_mondrian_independent_thresholds_and_fallback():
    p = [[.9,.1],[.8,.2],[.6,.4],[.5,.5]]
    mask = np.zeros((4,7),bool); mask[2:, :3] = True
    cp = ConformalPredictor(CLASSES, .5, True, 2).fit(p, ['rice']*4, mask)
    assert cp.thresholds['G1']['threshold'] == pytest.approx(.2)
    assert cp.thresholds['G2']['threshold'] == pytest.approx(.5)
    assert cp.thresholds['G3']['support'] == 0
    assert cp.predict_sets([[1,0]], np.ones((1,7),bool)).all()
    sparse = ConformalPredictor(CLASSES, .5, True, 3).fit(p, ['rice']*4, mask)
    assert all(np.isinf(v['threshold']) for v in sparse.thresholds.values())


def test_stage_separation_serialization_and_determinism(tmp_path):
    p = [[.8,.2],[.7,.3],[.6,.4]]
    a = ConformalPredictor(CLASSES, .5).fit(p, ['rice']*3)
    b = ConformalPredictor(CLASSES, .5).fit(p, ['rice']*3)
    assert a.thresholds == b.thresholds
    path = tmp_path/'provisional'/'threshold.json'
    a.save(path)
    loaded = ConformalPredictor.load(path)
    np.testing.assert_array_equal(a.predict_sets(p), loaded.predict_sets(p))
    with pytest.raises(ValueError): a.save(tmp_path/'final'/'x.json')
    with pytest.raises(ValueError): ConformalPredictor.load(path, expected_stage='final')
    with pytest.raises(ValueError): a.fit(p, ['rice']*3, partition='final_calibration')
    with pytest.raises(ValueError): a.predict_sets(p, classes=CLASSES[::-1])
    final = ConformalPredictor(CLASSES, stage='final')
    with pytest.raises(ValueError): final.fit(p, ['rice']*3)


@pytest.mark.parametrize('kind,noise', [('diag',None), ('full',None), ('full',.2)])
def test_m4_m7_m8_compatibility(kind, noise):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(60,7)); y = np.array(['rice']*30+['jute']*30)
    model = MarginalGaussianClassifier(kind, shrinkage=.5).fit(x,y)
    x[::2, :3] = np.nan
    p = model.predict_proba(x, ~np.isnan(x), noise)
    cp = ConformalPredictor(model.classes_, .1, True, 2).fit(p[:40],y[:40],~np.isnan(x[:40]))
    assert cp.predict_sets(p[40:],~np.isnan(x[40:]),classes=model.classes_).shape == (20,2)


def test_metrics_analytical():
    p = np.array([[.8,.2],[.4,.6],[.3,.7],[.5,.5]])
    sets = np.array([[1,0],[0,1],[0,0],[1,1]], bool)
    result = reliability_metrics(p, ['rice','rice','jute','jute'], sets, CLASSES, np.ones((4,7),bool))
    assert result['coverage'] == .5
    assert result['covered_count'] == 2 and result['count'] == 4
    assert result['mean_set_size'] == 1 and result['median_set_size'] == 1
    assert result['singleton_rate'] == .5 and result['singleton_accuracy'] == .5
    assert result['empty_rate'] == .25 and result['full_rate'] == .25
    assert result['abstention_rate'] == .5
    assert result['per_class']['rice']['coverage'] == .5
    assert result['observation_groups']['G1']['coverage'] is None
    assert result['brier_multiclass_sum'] == pytest.approx(.37)
    assert result['nll'] == pytest.approx(-np.log([.8,.4,.7,.5]).mean())
    assert result['ece'] == pytest.approx(.4)
    assert sum(b['count'] for b in result['ece_bins']) == 4


def test_no_singletons_has_undefined_accuracy():
    m = reliability_metrics([[.5,.5]], ['rice'], np.ones((1,2),bool), CLASSES, np.zeros((1,7),bool))
    assert m['singleton_accuracy'] is None


def test_temperature_separate_and_normalized():
    p = [[.9,.1],[.8,.2],[.3,.7],[.4,.6]]
    s = TemperatureScaler().fit(p, ['rice','jute','jute','rice'],CLASSES)
    out = s.transform(p,classes=CLASSES)
    np.testing.assert_allclose(out.sum(1),1)
    assert s.temperature > 0
    with pytest.raises(ValueError): s.fit(p, ['rice']*4,CLASSES,partition='final_calibration')


def test_development_roles_disjoint_and_prohibited_rows_not_parsed(monkeypatch):
    from phase2.experiments import e05_conformal as e
    original = e.pd.read_csv
    split = json.loads((e.P2/'data/splits/foundation.json').read_text())['partitions']
    forbidden = set(split['calibration']+split['test'])
    def guarded(path, **kwargs):
        assert 'skiprows' in kwargs
        assert all(kwargs['skiprows'](row+1) for row in forbidden)
        return original(path, **kwargs)
    monkeypatch.setattr(e.pd,'read_csv',guarded)
    fit, dev, parts, digest = load_permitted_data()
    assert len(fit) == 990 and len(dev) == 242
    roles = development_roles(parts['policy'],202605)
    assert [len(v) for v in roles.values()] == [44,110,88]
    assert len(set(sum(roles.values(),[]))) == 242
    assert not set(sum(roles.values(),[])) & forbidden
    assert roles == development_roles(parts['policy'],202605)
