import numpy as np
import pandas as pd
import pytest

from phase2.src.corruption import (
    CLIMATE_SHIFTS, FEATURES, MISSING_RATES, NOISE_MULTIPLIERS, STRUCTURED_MASKS,
    WEATHER, apply_climate_shift, apply_combined, apply_mar, apply_mcar, apply_mnar,
    apply_noise, apply_structured_mask, fit_feature_statistics, fit_noise_scales,
)


@pytest.fixture
def data():
    rng = np.random.default_rng(1234)
    fit = pd.DataFrame(rng.normal(size=(1000, 7)), columns=FEATURES)
    dev = pd.DataFrame(rng.normal(size=(800, 7)), columns=FEATURES)
    stats = fit_feature_statistics(fit)
    return fit, dev, stats, fit_noise_scales(fit)


def test_rate_grids():
    assert MISSING_RATES == tuple(i / 10 for i in range(8))
    assert NOISE_MULTIPLIERS == (0., .05, .1, .2, .3, .5)


@pytest.mark.parametrize("function", [apply_mcar, apply_mar, apply_mnar])
def test_seed_reproducibility_and_original_immutability(data, function):
    _, dev, stats, scales = data
    before = dev.copy(deep=True)
    kwargs = {"fit_scales":scales} if function is apply_mcar else {"fit_stats":stats}
    a = function(dev, .3, 17, row_ids=np.arange(1000, 1800), **kwargs)
    b = function(dev, .3, 17, row_ids=np.arange(1000, 1800), **kwargs)
    c = function(dev, .3, 18, row_ids=np.arange(1000, 1800), **kwargs)
    pd.testing.assert_frame_equal(a.observed, b.observed)
    pd.testing.assert_frame_equal(a.observation_mask, b.observation_mask)
    assert not a.observation_mask.equals(c.observation_mask)
    pd.testing.assert_frame_equal(dev, before)
    assert a.row_ids[0] == 1000


@pytest.mark.parametrize("function,kwargs", [
    (apply_mcar, {"fit_scales":None}), (apply_mar, {"fit_stats":None}), (apply_mnar, {"fit_stats":None})
])
def test_zero_missing_identity_and_semantics(data, function, kwargs):
    _, dev, stats, scales = data
    kwargs = {k:(scales if k == "fit_scales" else stats) for k in kwargs}
    result = function(dev, 0., 3, **kwargs)
    pd.testing.assert_frame_equal(result.observed, dev)
    assert result.observation_mask.to_numpy().all()
    assert result.observed.notna().equals(result.observation_mask)


def test_mcar_realized_rate_and_different_seed(data):
    _, dev, _, scales = data
    a = apply_mcar(dev, .4, 10, fit_scales=scales)
    b = apply_mcar(dev, .4, 11, fit_scales=scales)
    realized = 1 - a.observation_mask.to_numpy().mean()
    assert abs(realized - .4) < .02
    assert not a.observation_mask.equals(b.observation_mask)
    assert a.observed.isna().equals(~a.observation_mask)


def test_mar_uses_guaranteed_observed_weather_and_depends_on_them(data):
    _, dev, stats, _ = data
    result = apply_mar(dev, .4, 4, fit_stats=stats, strength=2.)
    assert result.observation_mask[list(WEATHER)].all().all()
    high = dev.temperature > dev.temperature.median()
    assert result.observation_mask.loc[high, "N"].mean() < result.observation_mask.loc[~high, "N"].mean()
    assert result.metadata["guaranteed_observed_covariates"] == ["temperature"]


def test_mnar_depends_on_hidden_value(data):
    _, dev, stats, _ = data
    result = apply_mnar(dev, .4, 23, fit_stats=stats, strength=2., targets=("N",))
    high = dev.N > dev.N.median()
    assert result.observation_mask.loc[high, "N"].mean() < result.observation_mask.loc[~high, "N"].mean()
    assert result.hidden_original.N.notna().all()
    assert result.observed.N.isna().equals(~result.observation_mask.N)
    assert "hidden target" in result.metadata["depends_on"]


def test_noise_variance_and_assumed_tracking(data):
    fit, dev, _, scales = data
    result = apply_noise(dev, scales, .2, 7, assumed_multiplier=.1)
    residual = result.observed.to_numpy() - dev.to_numpy()
    np.testing.assert_allclose(residual.var(axis=0, ddof=1), result.injected_noise_variance.to_numpy(), rtol=.2, atol=.01)
    np.testing.assert_allclose(result.assumed_noise_variance, scales**2 * .01)
    zero = apply_noise(dev, scales, 0., 7)
    pd.testing.assert_frame_equal(zero.observed, dev)


def test_climate_shift_units(data):
    _, dev, _, _ = data
    t = apply_climate_shift(dev, "temperature_plus_2C")
    np.testing.assert_allclose(t.observed.temperature, dev.temperature + 2)
    h = apply_climate_shift(dev, "humidity_minus_5pp")
    np.testing.assert_allclose(h.observed.humidity, dev.humidity - 5)
    r = apply_climate_shift(dev, "rainfall_minus_10pct")
    np.testing.assert_allclose(r.observed.rainfall, dev.rainfall * .9)
    assert set(CLIMATE_SHIFTS) == {"temperature_plus_2C", "temperature_plus_4C", "rainfall_minus_10pct", "rainfall_minus_20pct", "humidity_minus_5pp", "humidity_minus_10pp"}


def test_all_structured_masks(data):
    _, dev, _, _ = data
    assert len(STRUCTURED_MASKS) == 8
    for mask_id, observed in STRUCTURED_MASKS.items():
        result = apply_structured_mask(dev, mask_id)
        assert set(result.observation_mask.columns[result.observation_mask.all()]) == set(observed)
        assert result.observed.notna().equals(result.observation_mask)


def test_combined_reproducible_ordered_and_noise_variance_separate(data):
    _, dev, stats, _ = data
    a = apply_combined(dev, stats, 13, shift_id="temperature_plus_2C", noise_multiplier=.1,
                       missing_rate=.3, mechanism="MCAR", assumed_multiplier=.05)
    b = apply_combined(dev, stats, 13, shift_id="temperature_plus_2C", noise_multiplier=.1,
                       missing_rate=.3, mechanism="MCAR", assumed_multiplier=.05)
    pd.testing.assert_frame_equal(a.observed, b.observed)
    assert a.metadata["transformation_order"] == ["climate_shift", "gaussian_noise", "missingness"]
    np.testing.assert_allclose(a.injected_noise_variance, stats.loc[FEATURES,"std"]**2*.01)
    np.testing.assert_allclose(a.assumed_noise_variance, stats.loc[FEATURES,"std"]**2*.0025)
    assert a.hidden_original.equals(dev)


def test_calibration_and_test_never_used_by_corruption_api(data):
    _, dev, stats, scales = data
    ids = np.arange(5000, 5800)
    result = apply_mcar(dev, .2, 1, row_ids=ids, fit_scales=scales)
    assert set(result.row_ids) == set(ids)
    assert not set(result.row_ids).intersection(range(0, 528))
    assert not set(result.row_ids).intersection(range(1760, 2200))
    assert len(result.hidden_original) == len(result.observed) == 800

