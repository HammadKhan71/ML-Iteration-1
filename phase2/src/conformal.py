"""Model-agnostic LAC conformal sets. Calibration provenance is explicit."""
import json
from decimal import Decimal, ROUND_CEILING
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax

GROUPS = {"G1": [0, 2], "G2": [3, 4], "G3": [5, 7]}


def probabilities(values, classes):
    classes = list(classes)
    if len(classes) < 2 or len(set(classes)) != len(classes):
        raise ValueError("Need unique ordered class labels")
    p = np.asarray(values, dtype=float)
    if p.ndim != 2 or p.shape[1] != len(classes):
        raise ValueError("Probability columns must match class order")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Probabilities must be finite and in [0,1]")
    if not np.allclose(p.sum(axis=1), 1, atol=1e-8, rtol=0):
        raise ValueError("Probabilities must sum to one")
    return p


def label_codes(labels, classes, n):
    y = np.asarray(labels)
    if y.shape != (n,):
        raise ValueError("Labels must match rows")
    lookup = {c: i for i, c in enumerate(classes)}
    try:
        return np.array([lookup[c] for c in y], dtype=int)
    except (KeyError, TypeError) as error:
        raise ValueError("Unknown class label") from error


def scores(p, classes, labels=None):
    p = probabilities(p, classes)
    all_scores = 1 - p
    return all_scores if labels is None else all_scores[np.arange(len(p)), label_codes(labels, classes, len(p))]


def corrected_rank(n, alpha):
    if not isinstance(n, (int, np.integer)) or n < 0 or not 0 < alpha < 1:
        raise ValueError("Invalid support or alpha")
    # Decimal avoids spurious ceil(n + tiny_roundoff) at integer boundaries.
    return int((Decimal(int(n)+1)*(1-Decimal(str(alpha)))).to_integral_value(rounding=ROUND_CEILING))


def quantile(calibration_scores, alpha):
    s = np.asarray(calibration_scores, dtype=float)
    if s.ndim != 1 or not np.isfinite(s).all() or ((s < 0) | (s > 1)).any():
        raise ValueError("Invalid nonconformity scores")
    k = corrected_rank(len(s), alpha)
    return (float(np.partition(s, k-1)[k-1]) if k <= len(s) else float("inf")), k


def observation_groups(mask):
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.shape[1] != 7 or mask.dtype != bool:
        raise ValueError("Expected Boolean observation mask with seven features")
    count = mask.sum(axis=1)
    return np.where(count <= 2, "G1", np.where(count <= 4, "G2", "G3"))


class ConformalPredictor:
    def __init__(self, classes, alpha=.1, mondrian=False, min_support=20, stage="provisional"):
        self.classes = list(classes)
        probabilities(np.empty((0, len(self.classes))), self.classes)
        corrected_rank(0, alpha)
        if stage not in {"provisional", "final"} or not isinstance(min_support, int) or min_support < 1:
            raise ValueError("Invalid stage or minimum support")
        self.alpha, self.mondrian, self.min_support, self.stage = alpha, bool(mondrian), min_support, stage

    def fit(self, p, labels, mask=None, *, partition="development", provenance=None):
        expected = "development" if self.stage == "provisional" else "final_calibration"
        if partition != expected:
            raise ValueError("Threshold stage and calibration partition disagree")
        s = scores(p, self.classes, labels)
        groups = observation_groups(mask) if self.mondrian else np.repeat("all", len(s))
        if len(groups) != len(s):
            raise ValueError("Mask rows differ from probability rows")
        self.thresholds = {}
        for group in (GROUPS if self.mondrian else ["all"]):
            selected = s[groups == group]
            q, k = quantile(selected, self.alpha)
            fallback = len(selected) < self.min_support if self.mondrian else len(selected) == 0
            self.thresholds[group] = {"support": len(selected), "rank": k,
                "threshold": float("inf") if fallback else q,
                "fallback": "insufficient_support" if fallback else ("rank_exceeds_support" if np.isinf(q) else None),
                "nominal_coverage": 1-self.alpha}
        self.provenance = {"partition": partition, **(provenance or {})}
        return self

    def thresholds_for(self, n, mask=None):
        if not hasattr(self, "thresholds"):
            raise ValueError("Predictor has not been calibrated")
        groups = observation_groups(mask) if self.mondrian else np.repeat("all", n)
        if len(groups) != n:
            raise ValueError("Mask rows differ from probability rows")
        return np.array([self.thresholds[g]["threshold"] for g in groups])

    def predict_sets(self, p, mask=None, *, classes=None):
        if classes is not None and list(classes) != self.classes:
            raise ValueError("Posterior class order differs from threshold class order")
        p = probabilities(p, self.classes)
        return 1-p <= self.thresholds_for(len(p), mask)[:, None]

    def set_sizes(self, p, mask=None, *, classes=None):
        """Vectorized over arbitrary flattened Monte Carlo candidate batches."""
        return self.predict_sets(p, mask, classes=classes).sum(axis=1)

    def save(self, path):
        path = Path(path)
        if self.stage not in path.parts:
            raise ValueError("Artifact path must contain its provisional/final stage")
        value = {"version": 1, "classes": self.classes, "alpha": self.alpha,
            "mondrian": self.mondrian, "min_support": self.min_support, "stage": self.stage,
            "groups": GROUPS, "provenance": self.provenance,
            "thresholds": {g: {**v, "threshold": None if np.isinf(v["threshold"]) else v["threshold"]}
                           for g, v in self.thresholds.items()}, "null_threshold_means": "positive_infinity"}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, indent=2, allow_nan=False))

    @classmethod
    def load(cls, path, *, expected_stage="provisional"):
        value = json.loads(Path(path).read_text())
        if value["stage"] != expected_stage or expected_stage not in Path(path).parts:
            raise ValueError("Artifact stage mismatch")
        obj = cls(value["classes"], value["alpha"], value["mondrian"], value["min_support"], value["stage"])
        obj.thresholds = value["thresholds"]
        for v in obj.thresholds.values():
            if v["threshold"] is None:
                v["threshold"] = float("inf")
        obj.provenance = value["provenance"]
        return obj


class TemperatureScaler:
    """Optional layer; fit on development temperature rows, never threshold rows."""
    def fit(self, p, labels, classes, *, partition="development_temperature"):
        if partition not in {"fit_oof", "development_temperature"}:
            raise ValueError("Temperature fitting partition not allowed")
        self.classes = list(classes)
        p = probabilities(p, classes)
        y = label_codes(labels, classes, len(p))
        if not len(p):
            raise ValueError("Temperature fitting needs observations")
        def loss(log_t):
            out = softmax(np.log(np.clip(p, 1e-15, 1))/np.exp(log_t), axis=1)
            return -np.log(np.clip(out[np.arange(len(p)), y], 1e-15, 1)).mean()
        result = minimize_scalar(loss, bounds=(-4, 4), method="bounded")
        if not result.success:
            raise ValueError("Temperature optimization failed")
        self.temperature = float(np.exp(result.x))
        self.partition = partition
        return self

    def transform(self, p, *, classes):
        if list(classes) != self.classes:
            raise ValueError("Class order mismatch")
        p = probabilities(p, classes)
        return softmax(np.log(np.clip(p, 1e-15, 1))/self.temperature, axis=1)


def reliability_metrics(p, labels, sets, classes, mask, nominal_coverage=.9, ece_bins=10):
    p = probabilities(p, classes)
    n, c = p.shape
    y = label_codes(labels, classes, n)
    sets = np.asarray(sets)
    groups = observation_groups(mask)
    if not n or sets.shape != p.shape or sets.dtype != bool or len(groups) != n:
        raise ValueError("Nonempty matching sets, masks and probabilities required")
    if not 0 < nominal_coverage < 1 or not isinstance(ece_bins, int) or ece_bins < 1:
        raise ValueError("Invalid metric settings")
    sizes = sets.sum(1)
    covered = sets[np.arange(n), y]
    singleton = sizes == 1
    single_correct = singleton & covered
    pred = p.argmax(1)
    confidence = p.max(1)
    ece = 0.
    bins = []
    assignments = np.minimum((confidence*ece_bins).astype(int), ece_bins-1)
    for b in range(ece_bins):
        selected = assignments == b
        count = int(selected.sum())
        accuracy = float((pred[selected] == y[selected]).mean()) if count else None
        conf = float(confidence[selected].mean()) if count else None
        if count:
            ece += count/n*abs(accuracy-conf)
        bins.append({"bin": b, "count": count, "accuracy": accuracy, "confidence": conf})
    def coverage(selected):
        count = int(selected.sum())
        hits = int(covered[selected].sum())
        return {"count": count, "covered_count": hits, "coverage": hits/count if count else None}
    result = {**coverage(np.ones(n, bool)), "nominal_coverage": nominal_coverage,
        "coverage_gap": float(covered.mean()-nominal_coverage), "mean_set_size": float(sizes.mean()),
        "median_set_size": float(np.median(sizes)), "singleton_count": int(singleton.sum()),
        "singleton_rate": float(singleton.mean()), "singleton_correct_count": int(single_correct.sum()),
        "singleton_accuracy": float(single_correct.sum()/singleton.sum()) if singleton.any() else None,
        "empty_count": int((sizes == 0).sum()), "empty_rate": float((sizes == 0).mean()),
        "full_count": int((sizes == c).sum()), "full_rate": float((sizes == c).mean()),
        "abstention_rule": "abstain unless exactly one label", "abstention_count": int((sizes != 1).sum()),
        "abstention_rate": float((sizes != 1).mean()),
        "brier_multiclass_sum": float(((p-np.eye(c)[y])**2).sum(1).mean()),
        "nll": float(-np.log(np.clip(p[np.arange(n), y], 1e-15, 1)).mean()),
        "nll_clip": 1e-15, "ece": float(ece), "ece_bins": bins,
        "per_class": {str(label): coverage(y == i) for i, label in enumerate(classes)},
        "observation_groups": {g: coverage(groups == g) for g in GROUPS}}
    return result
