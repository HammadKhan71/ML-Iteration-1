"""Exact Gaussian classification with missing-feature marginalization.

Inputs and measurement variances are in the original feature units. The model
standardizes internally using fitting rows and converts variance by scale**2.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from .foundation import FEATURES


def gaussian_logpdf(x, mean, covariance, jitter=1e-10):
    """Stable multivariate Gaussian log density using Cholesky and triangular solves."""
    x = np.asarray(x, dtype=float)
    mean = np.asarray(mean, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    if x.ndim != 1 or mean.shape != x.shape or covariance.shape != (x.size, x.size):
        raise ValueError("Incompatible Gaussian input, mean, and covariance dimensions")
    if not np.isfinite(x).all() or not np.isfinite(mean).all() or not np.isfinite(covariance).all():
        raise ValueError("Gaussian parameters and observed inputs must be finite")
    if x.size == 0:
        return 0.0
    cov = (covariance + covariance.T) * 0.5
    eye = np.eye(x.size)
    scale = max(float(np.max(np.diag(cov))), 1.0)
    last_error = None
    for multiplier in (0.0, 1.0, 10.0, 100.0, 1000.0, 10000.0):
        try:
            chol = np.linalg.cholesky(cov + eye * (jitter * scale * multiplier))
            delta = np.linalg.solve(chol, x - mean)
            with np.errstate(over="ignore", invalid="ignore"):
                mahalanobis = float(delta @ delta)
            # Preserve a finite, comparable log score even for adversarially
            # large finite inputs instead of producing -inf - -inf posteriors.
            mahalanobis = min(mahalanobis, 1e300) if np.isfinite(mahalanobis) else 1e300
            return float(-0.5 * (x.size * np.log(2 * np.pi) +
                                 2 * np.log(np.diag(chol)).sum() + mahalanobis))
        except np.linalg.LinAlgError as exc:
            last_error = exc
    raise np.linalg.LinAlgError("Covariance is not positive definite after jitter escalation") from last_error


class MarginalGaussianClassifier:
    """Gaussian classifier with diagonal or full class covariance.

    ``noise_variance`` passed to prediction is the *assumed* independent additive
    measurement-error variance, in original feature units. Hidden/injected noise
    and labels are never accepted by this prediction interface.
    """
    def __init__(self, covariance_type="full", shrinkage=0.0, jitter=1e-8,
                 standardize=True, feature_names=None):
        if covariance_type not in {"full", "diag"}:
            raise ValueError("covariance_type must be 'full' or 'diag'")
        if not 0 <= shrinkage <= 1 or jitter <= 0:
            raise ValueError("shrinkage must be in [0,1] and jitter must be positive")
        self.covariance_type = covariance_type
        self.shrinkage = float(shrinkage)
        self.jitter = float(jitter)
        self.standardize = bool(standardize)
        self.feature_names = tuple(feature_names or FEATURES)
        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("Feature names must be unique")

    def fit(self, X, y):
        X = self._matrix(X)
        y = np.asarray(y)
        if y.ndim != 1 or y.size != X.shape[0] or y.size == 0:
            raise ValueError("y must be a nonempty one-dimensional label vector matching X")
        if np.isnan(X).any() or not np.isfinite(X).all():
            raise ValueError("fit requires complete finite fitting records")
        self.classes_, counts = np.unique(y, return_counts=True)
        self.class_prior_ = counts.astype(float) / counts.sum()
        self.log_class_prior_ = np.log(self.class_prior_)
        if self.standardize:
            self.scale_mean_ = X.mean(axis=0)
            self.scale_ = X.std(axis=0, ddof=0)
            self.scale_[self.scale_ < np.finfo(float).eps] = 1.0
        else:
            self.scale_mean_ = np.zeros(X.shape[1])
            self.scale_ = np.ones(X.shape[1])
        Z = (X - self.scale_mean_) / self.scale_
        self.means_ = []
        self.covariances_ = []
        for cls in self.classes_:
            zc = Z[y == cls]
            mean = zc.mean(axis=0)
            centered = zc - mean
            # Population (MLE) variance convention, matching GaussianNB's class variance.
            cov = centered.T @ centered / len(zc)
            diagonal = np.diag(np.diag(cov))
            cov = (1.0 - self.shrinkage) * cov + self.shrinkage * diagonal
            cov += self.jitter * np.eye(X.shape[1])
            self.means_.append(mean)
            self.covariances_.append(cov)
        self.means_ = np.asarray(self.means_)
        self.covariances_ = np.asarray(self.covariances_)
        self._factor_cache = {}
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(self.feature_names)
        return self

    def _matrix(self, X):
        if hasattr(X, "columns"):
            if list(X.columns) != list(self.feature_names):
                raise ValueError("Feature ordering does not match the configured feature names")
            X = X.to_numpy(dtype=float)
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2 or X.shape[1] != len(self.feature_names):
            raise ValueError("X must have shape (n_samples, n_features) in configured order")
        if np.isinf(X).any():
            raise ValueError("Infinite feature values are invalid")
        return X

    def transform_noise_variance(self, noise_variance):
        """Convert original-unit variance to the model's standardized units."""
        v = np.asarray(noise_variance, dtype=float)
        if not np.isfinite(v).all() or (v < 0).any():
            raise ValueError("Assumed measurement variance must be finite and nonnegative")
        if v.ndim == 0:
            v = np.full((1, self.n_features_in_), float(v))
        elif v.ndim == 1:
            if v.size != self.n_features_in_:
                raise ValueError("Feature-level variance has the wrong length")
            v = v[None, :]
        elif v.ndim == 2 and v.shape[1] == self.n_features_in_:
            pass
        else:
            raise ValueError("Variance must be scalar, (features,), or (samples, features)")
        return v / np.square(self.scale_)

    def predict_log_proba(self, X, observation_mask=None, noise_variance=None):
        if not hasattr(self, "_factor_cache"):
            self._factor_cache = {}
        X = self._matrix(X)
        n, d = X.shape
        inferred = ~np.isnan(X)
        if observation_mask is None:
            mask = inferred
        else:
            mask = np.asarray(observation_mask)
            if mask.dtype != np.bool_ or mask.shape != X.shape:
                raise ValueError("observation_mask must be a Boolean array with exactly X's shape")
            if not np.array_equal(mask, inferred):
                raise ValueError("Observation mask must agree exactly with NaN locations")
        if not np.isfinite(X[mask]).all():
            raise ValueError("Observed values must be finite")
        if noise_variance is None:
            noise = np.zeros((n, d))
        else:
            noise = self.transform_noise_variance(noise_variance)
            if noise.shape[0] == 1:
                noise = np.repeat(noise, n, axis=0)
            if noise.shape != (n, d):
                raise ValueError("Per-sample noise variance must match X")
        Z = (np.where(mask, X, self.scale_mean_) - self.scale_mean_) / self.scale_
        log_joint = np.empty((n, len(self.classes_)))
        # Group repeated observation/noise patterns: the marginalized covariance
        # is identical within each group, so factor it once and solve all rows as
        # a batch. This is algebraically the same exact submatrix likelihood.
        groups = {}
        for i in range(n):
            observed = np.flatnonzero(mask[i])
            if observed.size == 0:
                log_joint[i] = self.log_class_prior_
                continue
            key = (mask[i].tobytes(), noise[i, observed].tobytes())
            groups.setdefault(key, (observed, noise[i, observed].copy(), []))[2].append(i)
        for observed, assumed_variance, indices in groups.values():
            rows = np.asarray(indices, dtype=int)
            values = Z[np.ix_(rows, observed)]
            for c in range(len(self.classes_)):
                cache_key=(c,observed.tobytes(),assumed_variance.tobytes())
                factor=self._factor_cache.get(cache_key)
                if factor is None:
                    cov = self.covariances_[c][np.ix_(observed, observed)].copy()
                    cov[np.diag_indices_from(cov)] += assumed_variance
                    cov = (cov + cov.T) * 0.5
                    eye = np.eye(observed.size)
                    scale = max(float(np.max(np.diag(cov))), 1.0)
                    chol = None
                    for multiplier in (0.0, 1.0, 10.0, 100.0, 1000.0, 10000.0):
                        try:
                            chol = np.linalg.cholesky(cov + eye * (self.jitter * scale * multiplier))
                            break
                        except np.linalg.LinAlgError:
                            continue
                    if chol is None:
                        raise np.linalg.LinAlgError("Observed covariance is not positive definite after jitter")
                    factor=(chol,2.0*np.log(np.diag(chol)).sum())
                    self._factor_cache[cache_key]=factor
                chol,logdet=factor
                residual = values - self.means_[c, observed]
                solved = np.linalg.solve(chol, residual.T).T
                with np.errstate(over="ignore", invalid="ignore"):
                    mahalanobis = np.einsum("ij,ij->i", solved, solved)
                mahalanobis = np.nan_to_num(mahalanobis, nan=1e300, posinf=1e300, neginf=1e300)
                mahalanobis = np.minimum(mahalanobis, 1e300)
                log_joint[rows, c] = (self.log_class_prior_[c] - 0.5 * (
                    observed.size * np.log(2 * np.pi) + logdet + mahalanobis))
        return log_joint - logsumexp(log_joint, axis=1, keepdims=True)

    def predict_proba(self, X, observation_mask=None, noise_variance=None):
        return np.exp(self.predict_log_proba(X, observation_mask, noise_variance))

    def predict(self, X, observation_mask=None, noise_variance=None):
        idx = self.predict_log_proba(X, observation_mask, noise_variance).argmax(axis=1)
        return self.classes_[idx]

    def diagnostics(self):
        if not hasattr(self, "covariances_"):
            raise ValueError("Model has not been fitted")
        rows = []
        for label, cov in zip(self.classes_, self.covariances_):
            eig = np.linalg.eigvalsh(cov)
            rows.append({"class": str(label), "min_eigenvalue": float(eig.min()),
                         "max_eigenvalue": float(eig.max()),
                         "condition_number": float(eig.max() / eig.min()),
                         "mean_abs_offdiag_correlation": float(_mean_abs_corr(cov))})
        return rows


def _mean_abs_corr(cov):
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    off = corr[~np.eye(len(corr), dtype=bool)]
    return float(np.mean(np.abs(off))) if off.size else 0.0
