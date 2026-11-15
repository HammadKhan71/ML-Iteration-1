from __future__ import annotations
import logging
from sklearn.ensemble import BaggingClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

logger = logging.getLogger(__name__)


def build_egnb(var_smoothing=1e-8, random_state=42):
    """Enhanced Gaussian Naive Bayes: StandardScaler + GNB(var_smoothing=1e-8).
    Paper: Sawant et al. 2026 -- Accuracy 99.55%, Precision 99.56%, Recall 99.55%, F1 99.54%."""
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("gnb",    GaussianNB(var_smoothing=var_smoothing)),
    ])
    logger.info("Built EGNB: StandardScaler + GaussianNB(var_smoothing=%s)", var_smoothing)
    return pipe


def build_plain_gnb():
    """Diagnostic baseline: raw features, default var_smoothing=1e-9. NOT a paper model."""
    return GaussianNB()


def build_random_forest(n_estimators=100, criterion="gini", random_state=42):
    """Random Forest: 100 trees, Gini criterion (both paper-specified). Accuracy 99.32%."""
    logger.info("Built RandomForest(n=%d, crit=%s, seed=%d)", n_estimators, criterion, random_state)
    return RandomForestClassifier(
        n_estimators=n_estimators, criterion=criterion,
        random_state=random_state, n_jobs=-1)


def build_bagging(random_state=42):
    """Bagging with Decision Tree base estimators (paper-specified). Accuracy 99.09%."""
    logger.info("Built BaggingClassifier(base=DecisionTree, seed=%d)", random_state)
    return BaggingClassifier(
        estimator=DecisionTreeClassifier(random_state=random_state),
        random_state=random_state, n_jobs=-1)


def build_decision_tree(criterion="gini", random_state=42):
    """Decision Tree with Gini criterion (paper-specified)."""
    logger.info("Built DecisionTree(crit=%s, seed=%d)", criterion, random_state)
    return DecisionTreeClassifier(criterion=criterion, random_state=random_state)


def build_gradient_boosting(random_state=42):
    """Gradient Boosting Classifier (paper-specified). Accuracy 98.18%, F1 98.19%."""
    logger.info("Built GradientBoostingClassifier(seed=%d)", random_state)
    return GradientBoostingClassifier(random_state=random_state)


def get_all_models(cfg=None):
    """Return ordered dict of model_name -> estimator using settings from cfg dict."""
    if cfg is None:
        cfg = {}
    seed     = cfg.get("random_seed", 42)
    rf_cfg   = cfg.get("random_forest", {})
    egnb_cfg = cfg.get("egnb", {})
    return {
        "EGNB":             build_egnb(
                                var_smoothing=egnb_cfg.get("var_smoothing", 1e-8),
                                random_state=seed),
        "RandomForest":     build_random_forest(
                                n_estimators=rf_cfg.get("n_estimators", 100),
                                criterion=rf_cfg.get("criterion", "gini"),
                                random_state=seed),
        "Bagging":          build_bagging(random_state=seed),
        "DecisionTree":     build_decision_tree(random_state=seed),
        "GradientBoosting": build_gradient_boosting(random_state=seed),
        "PlainGNB":         build_plain_gnb(),
    }
