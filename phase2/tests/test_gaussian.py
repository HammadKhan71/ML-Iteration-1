import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import multivariate_normal
from sklearn.naive_bayes import GaussianNB

from phase2.src.foundation import FEATURES
from phase2.src.gaussian import MarginalGaussianClassifier, gaussian_logpdf


def example():
    rng = np.random.default_rng(9)
    x0 = rng.multivariate_normal([0, 1, -1, 2, 0, .5, -2],
                                [[2,.3,0,0,0,0,0],[.3,1,0,0,0,0,0],[0,0,1,0,0,0,0],[0,0,0,1,0,0,0],[0,0,0,0,1,0,0],[0,0,0,0,0,1,0],[0,0,0,0,0,0,1]], 60)
    x1 = rng.multivariate_normal([2,-1,1,-2,1,-.5,1], np.eye(7)*1.5, 60)
    X = pd.DataFrame(np.vstack([x0,x1]), columns=FEATURES)
    y = np.array(["alpha"]*len(x0)+["beta"]*len(x1))
    return X, y


def test_gaussian_logpdf_matches_scipy():
    cov = np.array([[2., .4], [.4, 1.3]])
    point, mean = np.array([.2, -1.4]), np.array([1., .5])
    assert gaussian_logpdf(point, mean, cov, jitter=1e-12) == pytest.approx(
        multivariate_normal.logpdf(point, mean=mean, cov=cov), abs=1e-10)


def test_full_input_classifier_matches_independent_reference():
    X, y = example()
    model = MarginalGaussianClassifier("full", shrinkage=0, jitter=1e-10).fit(X, y)
    point = X.iloc[[0]].to_numpy()[0]
    logits = []
    z = (point-model.scale_mean_)/model.scale_
    for i in range(2):
        logits.append(np.log(.5)+multivariate_normal.logpdf(z, mean=model.means_[i], cov=model.covariances_[i]))
    reference = np.exp(logits - np.logaddexp.reduce(logits))
    np.testing.assert_allclose(model.predict_proba(X.iloc[[0]])[0], reference, atol=2e-8)


def test_diagonal_marginalization_matches_gaussian_nb():
    X, y = example()
    m = MarginalGaussianClassifier("diag", shrinkage=1, jitter=1e-12, standardize=False).fit(X, y)
    for mask_bits in ([1,0,1,1,0,1,1], [0,1,0,1,1,1,0], [1]*7):
        mask = np.array(mask_bits, bool)[None,:]
        row = X.iloc[[0]].to_numpy().copy(); row[~mask] = np.nan
        nb = GaussianNB().fit(X.loc[:, mask[0]], y)
        np.testing.assert_allclose(m.predict_proba(row, mask), nb.predict_proba(X.iloc[[0]].loc[:, mask[0]]), atol=1e-7)


def test_exact_marginalization_all_128_masks():
    X, y = example()
    model = MarginalGaussianClassifier("full", shrinkage=.25).fit(X, y)
    row = X.iloc[[1]].to_numpy()
    for bits in range(128):
        mask = np.array([bool(bits & (1 << i)) for i in range(7)])[None,:]
        corrupted = row.copy(); corrupted[~mask] = np.nan
        proba = model.predict_proba(corrupted, mask)
        assert proba.shape == (1,2) and np.isfinite(proba).all()
        assert proba.sum() == pytest.approx(1.0)


def test_all_missing_returns_priors():
    X,y=example(); model=MarginalGaussianClassifier().fit(X,y)
    x=np.full((2,7),np.nan); mask=np.zeros_like(x,dtype=bool)
    np.testing.assert_allclose(model.predict_proba(x,mask),np.tile(model.class_prior_,(2,1)))


def test_zero_noise_parity_full_covariance():
    X,y=example(); m7=MarginalGaussianClassifier("full",shrinkage=.5).fit(X,y)
    m8=MarginalGaussianClassifier("full",shrinkage=.5).fit(X,y)
    np.testing.assert_allclose(m7.predict_proba(X),m8.predict_proba(X,noise_variance=0),atol=1e-12)


def test_noise_variance_standardization_uses_squared_scale():
    X,y=example(); model=MarginalGaussianClassifier().fit(X,y)
    raw=np.arange(1,8,dtype=float)**2
    np.testing.assert_allclose(model.transform_noise_variance(raw)[0],raw/model.scale_**2)


def test_covariance_shrinkage_positive_definite_and_stable_near_singular():
    X,y=example(); X.loc[:,FEATURES[1]]=X[FEATURES[0]]
    model=MarginalGaussianClassifier(shrinkage=0,jitter=1e-8).fit(X,y)
    assert min(np.linalg.eigvalsh(c).min() for c in model.covariances_) > 0
    assert np.isfinite(model.predict_proba(X.iloc[:4])).all()


def test_extreme_inputs_stay_finite_and_normalized():
    X,y=example(); model=MarginalGaussianClassifier(shrinkage=.5).fit(X,y)
    pred=model.predict_proba(np.full((2,7),1e100))
    assert np.isfinite(pred).all(); np.testing.assert_allclose(pred.sum(1),1)


def test_class_ordering_is_deterministic():
    X,y=example(); a=MarginalGaussianClassifier().fit(X,y); b=MarginalGaussianClassifier().fit(X,y)
    assert a.classes_.tolist()==["alpha","beta"]
    np.testing.assert_array_equal(a.classes_,b.classes_)
    np.testing.assert_array_equal(a.means_,b.means_)


@pytest.mark.parametrize("mask", [np.ones((1,7),dtype=int), np.ones((2,7),bool)])
def test_invalid_observation_masks_rejected(mask):
    X,y=example(); model=MarginalGaussianClassifier().fit(X,y)
    with pytest.raises(ValueError): model.predict_proba(X.iloc[[0]],mask)


@pytest.mark.parametrize("variance", [-1, np.nan, [1,2]])
def test_invalid_noise_variance_rejected(variance):
    X,y=example(); model=MarginalGaussianClassifier().fit(X,y)
    with pytest.raises(ValueError): model.predict_proba(X.iloc[[0]],noise_variance=variance)


def test_mask_nan_consistency_rejected():
    X,y=example(); model=MarginalGaussianClassifier().fit(X,y)
    with pytest.raises(ValueError,match="agree"):
        model.predict_proba(X.iloc[[0]],np.zeros((1,7),dtype=bool))


def test_deterministic_model_fit():
    X,y=example(); a=MarginalGaussianClassifier(shrinkage=.25).fit(X,y); b=MarginalGaussianClassifier(shrinkage=.25).fit(X,y)
    np.testing.assert_array_equal(a.covariances_,b.covariances_)
    np.testing.assert_array_equal(a.predict_proba(X),b.predict_proba(X))


def test_saved_prompt02_scenario_interface_and_development_only():
    root=Path(__file__).resolve().parents[2]
    manifest=json.loads((root/"phase2/results/corruption/manifest.json").read_text())
    assert manifest["partition"]=="policy" and manifest["calibration_and_locked_test_used"] is False
    obs=pd.read_csv(root/"phase2/results/corruption/development_observations.csv")
    mask=pd.read_csv(root/"phase2/results/corruption/development_masks.csv")
    scenario=obs.scenario_id.iloc[0]
    features=obs.loc[obs.scenario_id==scenario,FEATURES].reset_index(drop=True)
    masks=mask.loc[mask.scenario_id==scenario,FEATURES].to_numpy(bool)
    X,y=example(); model=MarginalGaussianClassifier().fit(X,y)
    proba=model.predict_proba(features,masks)
    assert proba.shape[0]==242 and np.isfinite(proba).all()

