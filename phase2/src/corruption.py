"""Reproducible simulated corruptions. Clean inputs are never modified."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .foundation import FEATURES

WEATHER = ("temperature", "humidity", "rainfall")
SOIL = ("N", "P", "K", "ph")
MISSING_RATES = tuple(i / 10 for i in range(8))
NOISE_MULTIPLIERS = (0.0, 0.05, 0.10, 0.20, 0.30, 0.50)
STRUCTURED_MASKS = {
    "S1_all": FEATURES,
    "S2_weather_only": WEATHER,
    "S3_weather_and_ph": WEATHER + ("ph",),
    "S4_npk_only": ("N", "P", "K"),
    "S5_missing_nitrogen": tuple(f for f in FEATURES if f != "N"),
    "S6_missing_phosphorus_potassium": tuple(f for f in FEATURES if f not in ("P", "K")),
    "S7_soil_only": SOIL,
    "S8_no_measurements": (),
}
CLIMATE_SHIFTS = {
    "temperature_plus_2C": {"temperature": 2.0},
    "temperature_plus_4C": {"temperature": 4.0},
    "rainfall_minus_10pct": {"rainfall": -0.10},
    "rainfall_minus_20pct": {"rainfall": -0.20},
    "humidity_minus_5pp": {"humidity": -5.0},
    "humidity_minus_10pp": {"humidity": -10.0},
}


@dataclass(frozen=True)
class CorruptionResult:
    row_ids: np.ndarray
    observed: pd.DataFrame
    observation_mask: pd.DataFrame
    hidden_original: pd.DataFrame
    injected_noise_variance: pd.Series
    assumed_noise_variance: pd.Series
    metadata: dict


def _validate_frame(frame):
    if list(frame.columns) != FEATURES:
        raise ValueError(f"Expected feature columns in order: {FEATURES}")
    values = frame.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Corruption input must contain finite, complete features")


def fit_noise_scales(fit_frame):
    """Per-feature standard deviations computed from fitting rows only."""
    _validate_frame(fit_frame)
    scales = fit_frame.std(ddof=1).astype(float)
    if (scales <= 0).any() or not np.isfinite(scales).all():
        raise ValueError("Every fitting feature must have a finite positive standard deviation")
    return scales


def fit_feature_statistics(fit_frame):
    """Fitting-only means and sample standard deviations for corruption mechanisms."""
    _validate_frame(fit_frame)
    stats = pd.DataFrame({"mean":fit_frame.mean(), "std":fit_frame.std(ddof=1)}, index=FEATURES)
    if not np.isfinite(stats.to_numpy()).all() or (stats["std"] <= 0).any():
        raise ValueError("Fitting features need finite means and positive standard deviations")
    return stats


def _result(clean, noisy, mask, row_ids, injected, assumed, metadata):
    return CorruptionResult(
        row_ids=np.asarray(row_ids).copy(),
        observed=noisy.where(mask, np.nan).copy(),
        observation_mask=mask.astype(bool).copy(),
        hidden_original=clean.copy(),
        injected_noise_variance=injected.copy(),
        assumed_noise_variance=assumed.copy(),
        metadata=dict(metadata),
    )


def _noise(clean, scales, multiplier, seed):
    if multiplier not in NOISE_MULTIPLIERS:
        raise ValueError(f"Unsupported noise multiplier: {multiplier}")
    rng = np.random.default_rng(seed)
    standard_deviation = scales.loc[FEATURES] * multiplier
    added = rng.normal(0.0, standard_deviation.to_numpy(), size=clean.shape)
    noisy = clean + added
    injected = pd.Series(np.square(standard_deviation.to_numpy()), index=FEATURES, dtype=float)
    return noisy, injected


def _validate_rate(rate):
    if rate not in MISSING_RATES:
        raise ValueError("Missing rate must be 0%, 10%, ..., 70%")


def _mask_result(clean, noisy, mask, row_ids, injected, assumed, metadata):
    return _result(clean, noisy, mask, row_ids, injected, assumed, metadata)


def no_corruption(frame, row_ids=None):
    _validate_frame(frame)
    ids = np.arange(len(frame)) if row_ids is None else row_ids
    mask = pd.DataFrame(True, index=frame.index, columns=FEATURES)
    zeros = pd.Series(0.0, index=FEATURES)
    return _result(frame, frame, mask, ids, zeros, zeros, {"mechanism": "clean", "simulated": False})


def apply_mcar(frame, missing_rate, seed, row_ids=None, missing_features=FEATURES, fit_scales=None):
    _validate_frame(frame)
    _validate_rate(missing_rate)
    ids = np.arange(len(frame)) if row_ids is None else np.asarray(row_ids)
    if len(ids) != len(frame) or len(set(ids.tolist())) != len(ids):
        raise ValueError("row_ids must be unique and match the input length")
    unknown = set(missing_features) - set(FEATURES)
    if unknown:
        raise ValueError(f"Unknown missing features: {sorted(unknown)}")
    rng = np.random.default_rng(seed)
    mask = pd.DataFrame(True, index=frame.index, columns=FEATURES)
    selected = rng.random((len(frame), len(missing_features))) < missing_rate
    mask.loc[:, list(missing_features)] = ~selected
    injected = pd.Series(0.0, index=FEATURES)
    return _mask_result(frame, frame, mask, ids, injected, injected,
                        {"mechanism":"MCAR", "missing_rate_target":missing_rate, "seed":seed, "simulated":True})


def apply_mar(frame, missing_rate, seed, row_ids=None, strength=1.0, fit_stats=None):
    """MAR affects soil tests only; temperature, humidity and rainfall stay observed."""
    _validate_frame(frame)
    _validate_rate(missing_rate)
    if not np.isfinite(strength) or strength < 0:
        raise ValueError("MAR strength must be finite and nonnegative")
    ids = np.arange(len(frame)) if row_ids is None else np.asarray(row_ids)
    if len(ids) != len(frame) or len(set(ids.tolist())) != len(ids):
        raise ValueError("row_ids must be unique and match the input length")
    # Each target's log odds depend only on guaranteed-observed weather features.
    climate = frame[list(WEATHER)].to_numpy(dtype=float)
    stats = fit_feature_statistics(frame) if fit_stats is None else fit_stats
    means = stats.loc[list(WEATHER), "mean"].to_numpy()
    stds = stats.loc[list(WEATHER), "std"].to_numpy()
    if (stds <= 0).any():
        raise ValueError("MAR covariate scales must be positive")
    z = (climate - means) / stds
    # Temperature is guaranteed observed and standardized with fitting-only statistics.
    score = strength * z[:, 0]
    if missing_rate == 0:
        probabilities = np.zeros((len(frame), len(SOIL)))
    else:
        probability = 1 / (1 + np.exp(-np.clip(score + np.log(missing_rate / (1 - missing_rate)), -30, 30)))
        probabilities = np.repeat(probability[:, None], len(SOIL), axis=1)
    rng = np.random.default_rng(seed)
    mask = pd.DataFrame(True, index=frame.index, columns=FEATURES)
    mask.loc[:, list(SOIL)] = rng.random(probabilities.shape) >= probabilities
    injected = pd.Series(0.0, index=FEATURES)
    return _mask_result(frame, frame, mask, ids, injected, injected,
                        {"mechanism":"MAR", "missing_rate_target":missing_rate, "seed":seed,
                         "strength":strength, "targets":list(SOIL), "guaranteed_observed_covariates":["temperature"],
                         "simulated":True})


def apply_mnar(frame, missing_rate, seed, row_ids=None, strength=1.0, targets=FEATURES, fit_stats=None):
    """MNAR target-feature failure odds depend on that feature's hidden value."""
    _validate_frame(frame)
    _validate_rate(missing_rate)
    if not np.isfinite(strength) or strength < 0:
        raise ValueError("MNAR strength must be finite and nonnegative")
    ids = np.arange(len(frame)) if row_ids is None else np.asarray(row_ids)
    if len(ids) != len(frame) or len(set(ids.tolist())) != len(ids):
        raise ValueError("row_ids must be unique and match the input length")
    if set(targets) - set(FEATURES):
        raise ValueError("Unknown MNAR target feature")
    values = frame.loc[:, list(targets)].to_numpy(dtype=float)
    stats = fit_feature_statistics(frame) if fit_stats is None else fit_stats
    means = stats.loc[list(targets), "mean"].to_numpy()
    stds = stats.loc[list(targets), "std"].to_numpy()
    if (stds <= 0).any():
        raise ValueError("MNAR target scales must be positive")
    z = (values - means) / stds
    # The intercept is fixed from the requested marginal rate, never calibrated on dev/test rows.
    probabilities = np.zeros_like(z)
    for j in range(z.shape[1]):
        if missing_rate == 0:
            continue
        intercept = np.log(missing_rate / (1 - missing_rate))
        probabilities[:, j] = 1 / (1 + np.exp(-np.clip(intercept + strength * z[:, j], -40, 40)))
    rng = np.random.default_rng(seed)
    mask = pd.DataFrame(True, index=frame.index, columns=FEATURES)
    mask.loc[:, list(targets)] = rng.random(probabilities.shape) >= probabilities
    injected = pd.Series(0.0, index=FEATURES)
    return _mask_result(frame, frame, mask, ids, injected, injected,
                        {"mechanism":"MNAR", "missing_rate_target":missing_rate, "seed":seed,
                         "strength":strength, "targets":list(targets),
                         "depends_on":"standardized value of the hidden target feature", "simulated":True})


def apply_structured_mask(frame, mask_id, row_ids=None):
    _validate_frame(frame)
    if mask_id not in STRUCTURED_MASKS:
        raise ValueError(f"Unknown structured mask: {mask_id}")
    ids = np.arange(len(frame)) if row_ids is None else np.asarray(row_ids)
    if len(ids) != len(frame) or len(set(ids.tolist())) != len(ids):
        raise ValueError("row_ids must be unique and match the input length")
    observed = set(STRUCTURED_MASKS[mask_id])
    mask = pd.DataFrame({feature: feature in observed for feature in FEATURES}, index=frame.index)
    zero = pd.Series(0.0, index=FEATURES)
    return _result(frame, frame, mask, ids, zero, zero,
                   {"mechanism":"structured", "scenario_id":mask_id, "simulated":True})


def apply_noise(frame, fit_scales, multiplier, seed, row_ids=None, assumed_multiplier=None):
    _validate_frame(frame)
    ids = np.arange(len(frame)) if row_ids is None else np.asarray(row_ids)
    if len(ids) != len(frame) or len(set(ids.tolist())) != len(ids):
        raise ValueError("row_ids must be unique and match the input length")
    if list(fit_scales.index) != FEATURES:
        raise ValueError("fit_scales must be ordered by the seven feature columns")
    noisy, injected = _noise(frame, fit_scales, multiplier, seed)
    assumed = injected if assumed_multiplier is None else pd.Series(
        np.square(fit_scales.to_numpy() * assumed_multiplier), index=FEATURES
    )
    mask = pd.DataFrame(True, index=frame.index, columns=FEATURES)
    return _result(frame, noisy, mask, ids, injected, assumed,
                   {"mechanism":"Gaussian noise", "noise_multiplier_injected":multiplier,
                    "noise_multiplier_assumed":multiplier if assumed_multiplier is None else assumed_multiplier,
                    "seed":seed, "simulated":True})


def apply_climate_shift(frame, shift_id, row_ids=None):
    _validate_frame(frame)
    if shift_id not in CLIMATE_SHIFTS:
        raise ValueError(f"Unknown climate shift: {shift_id}")
    ids = np.arange(len(frame)) if row_ids is None else np.asarray(row_ids)
    if len(ids) != len(frame) or len(set(ids.tolist())) != len(ids):
        raise ValueError("row_ids must be unique and match the input length")
    shifted = frame.copy(deep=True)
    spec = CLIMATE_SHIFTS[shift_id]
    for feature, delta in spec.items():
        if feature == "rainfall":
            shifted[feature] *= 1 + delta
        else:
            shifted[feature] += delta
    zero = pd.Series(0.0, index=FEATURES)
    mask = pd.DataFrame(True, index=frame.index, columns=FEATURES)
    return _result(frame, shifted, mask, ids, zero, zero,
                   {"mechanism":"climate shift", "scenario_id":shift_id, "shift":spec, "simulated":True})


def apply_combined(frame, fit_stats, seed, row_ids=None, shift_id=None,
                   noise_multiplier=0.0, missing_rate=0.0, mechanism="MCAR",
                   assumed_multiplier=None, strength=1.0):
    """Order is fixed: climate shift, additive Gaussian noise, then missingness."""
    _validate_frame(frame)
    _validate_rate(missing_rate)
    ids = np.arange(len(frame)) if row_ids is None else np.asarray(row_ids)
    shifted = frame.copy(deep=True) if shift_id is None else apply_climate_shift(frame, shift_id, ids).observed
    fit_scales = fit_stats.loc[FEATURES, "std"]
    noisy, injected = _noise(shifted, fit_scales, noise_multiplier, seed)
    assumed_rate = noise_multiplier if assumed_multiplier is None else assumed_multiplier
    assumed = pd.Series(np.square(fit_scales.to_numpy() * assumed_rate), index=FEATURES)
    if mechanism == "MCAR":
        rng = np.random.default_rng(seed + 1)
        mask = pd.DataFrame(rng.random(noisy.shape) >= missing_rate, index=frame.index, columns=FEATURES)
    elif mechanism == "MAR":
        mask_result = apply_mar(shifted, missing_rate, seed + 1, ids, strength, fit_stats)
        mask = mask_result.observation_mask
    elif mechanism == "MNAR":
        mask_result = apply_mnar(shifted, missing_rate, seed + 1, ids, strength, fit_stats=fit_stats)
        mask = mask_result.observation_mask
    else:
        raise ValueError("mechanism must be MCAR, MAR or MNAR")
    return _result(frame, noisy, mask, ids, injected, assumed,
                   {"mechanism":f"combined {mechanism}", "seed":seed, "shift_id":shift_id,
                    "noise_multiplier_injected":noise_multiplier,
                    "noise_multiplier_assumed":assumed_rate, "missing_rate_target":missing_rate,
                    "transformation_order":["climate_shift", "gaussian_noise", "missingness"],
                    "mar_covariates_observed":list(WEATHER) if mechanism == "MAR" else None,
                    "mnar_dependency":"hidden shifted-and-noisy target value" if mechanism == "MNAR" else None,
                    "simulated":True})
