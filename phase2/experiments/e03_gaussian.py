"""Prompt 03: fit models and tune covariance shrinkage using fit-only CV."""
from __future__ import annotations

import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from phase2.src.corruption import (
    FEATURES, apply_combined, apply_mcar, apply_noise, apply_structured_mask,
    fit_feature_statistics, fit_noise_scales,
)
from phase2.src.foundation import load_verified, write_json
from phase2.src.gaussian import MarginalGaussianClassifier

ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]
P2 = ROOT / "phase2"
SHRINKAGE = (0.0, .05, .10, .25, .50, .75, 1.0)
SELECTION_OBJECTIVE = "maximize mean macro-F1 over clean, MCAR-30%, weather-only structured, noise-20% (matched), and combined MCAR-20%/noise-10% simulated validation scenarios; deterministic tie-break to larger shrinkage for stability"


def model_factories(shrinkage):
    return {
        # The imputer makes this standard GNB baseline callable under simulated
        # missingness; it is fitted only on the fitting partition.
        "M1_GNB": Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                            ("classifier", GaussianNB())]),
        "Phase2_EGNB": Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                                  ("scale", StandardScaler()), ("classifier", GaussianNB(var_smoothing=1e-8))]),
        "M2_EGNB_median": Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                                      ("scale", StandardScaler()), ("classifier", GaussianNB(var_smoothing=1e-8))]),
        "M3_EGNB_knn": Pipeline([("imputer", KNNImputer(n_neighbors=5, keep_empty_features=True)),
                                  ("scale", StandardScaler()), ("classifier", GaussianNB(var_smoothing=1e-8))]),
        "M5_RF_median": Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                                    ("classifier", RandomForestClassifier(n_estimators=300, min_samples_leaf=1,
                                                                          random_state=42, n_jobs=1))]),
        "M6_HGB_median": Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                                     ("classifier", HistGradientBoostingClassifier(max_iter=150, random_state=42))]),
        "M4_GNB_marginal": MarginalGaussianClassifier("diag", shrinkage=1.0, jitter=1e-8),
        "M7_full_marginal": MarginalGaussianClassifier("full", shrinkage=shrinkage, jitter=1e-8),
        "M8_noise_aware": MarginalGaussianClassifier("full", shrinkage=shrinkage, jitter=1e-8),
    }


def _predict(name, model, X, result=None, noise_variance=None):
    if isinstance(model, MarginalGaussianClassifier):
        mask = None if result is None else result.observation_mask.to_numpy(dtype=bool)
        assumed = noise_variance
        if name == "M8_noise_aware" and result is not None:
            assumed = np.asarray(result.assumed_noise_variance)[None, :]
        return model.predict(X, mask, assumed), model.predict_proba(X, mask, assumed)
    # Ordinary sklearn baselines have no exact marginal/noise likelihood; their
    # imputer sees only the observation values, never hidden references.
    values = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=FEATURES)
    return model.predict(values), model.predict_proba(values)


def select_shrinkage(fit_x, fit_y, fit_row_ids, folds=3, seed=42):
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    records = []
    clean_only = []
    for fold_id, (tr, va) in enumerate(cv.split(fit_x, fit_y)):
        train_x, valid_x = fit_x.iloc[tr].reset_index(drop=True), fit_x.iloc[va].reset_index(drop=True)
        train_y, valid_y = fit_y.iloc[tr].to_numpy(), fit_y.iloc[va].to_numpy()
        row_ids = np.asarray(fit_row_ids)[va]
        stats = fit_feature_statistics(train_x)
        scales = fit_noise_scales(train_x)
        scenarios = {
            "clean": None,
            "MCAR_30": apply_mcar(valid_x, .3, seed + fold_id * 17, row_ids, fit_scales=scales),
            "weather_only": apply_structured_mask(valid_x, "S2_weather_only", row_ids),
            "noise_20_matched": apply_noise(valid_x, scales, .2, seed + fold_id * 19, row_ids),
            "combined_MCAR_20_noise_10": apply_combined(valid_x, stats, seed + fold_id * 23,
                                                          row_ids, noise_multiplier=.1,
                                                          missing_rate=.2, mechanism="MCAR"),
        }
        for lam in SHRINKAGE:
            model = MarginalGaussianClassifier("full", shrinkage=lam, jitter=1e-8).fit(train_x, train_y)
            scenario_scores = {}
            for scenario, result in scenarios.items():
                X = valid_x if result is None else result.observed
                mask = None if result is None else result.observation_mask.to_numpy()
                assumed = None if result is None else result.assumed_noise_variance.to_numpy()
                pred = model.predict(X, mask, assumed)
                score = f1_score(valid_y, pred, average="macro", zero_division=0)
                scenario_scores[scenario] = float(score)
                records.append({"fold":fold_id, "shrinkage":lam, "scenario":scenario,
                                "macro_f1":float(score), "train_rows":len(tr), "validation_rows":len(va),
                                "corruption_scales_from_fold_train":True})
            clean_only.append({"fold":fold_id, "shrinkage":lam, "macro_f1":scenario_scores["clean"]})
    rows = pd.DataFrame(records)
    summary = rows.groupby(["shrinkage", "scenario"], as_index=False).macro_f1.mean()
    aggregate = summary.groupby("shrinkage", as_index=False).macro_f1.mean().rename(columns={"macro_f1":"objective_mean_macro_f1"})
    best = aggregate.sort_values(["objective_mean_macro_f1", "shrinkage"], ascending=[False, False]).iloc[0]
    clean_frame = pd.DataFrame(clean_only).groupby("shrinkage", as_index=False).macro_f1.mean()
    clean_best = clean_frame.sort_values(["macro_f1", "shrinkage"], ascending=[False, False]).iloc[0]
    return float(best.shrinkage), float(clean_best.shrinkage), rows, aggregate, summary


def _load_inputs(csv_path):
    split = json.loads((P2 / "data/splits/foundation.json").read_text())
    assert {k:len(v) for k,v in split["partitions"].items()} == {"fit":990,"policy":242,"calibration":528,"test":440}
    audit = json.loads((ROOT / "outputs/data_audit.json").read_text())
    frame = load_verified(csv_path, audit)
    fit_ids, dev_ids = split["partitions"]["fit"], split["partitions"]["policy"]
    return frame, fit_ids, dev_ids


def _generate_smoke_scenarios(clean, ids, fit_x):
    stats, scales = fit_feature_statistics(fit_x), fit_noise_scales(fit_x)
    out = {"clean":None,
           "MCAR30":apply_mcar(clean,.3,702,ids,fit_scales=scales),
           "weather_only":apply_structured_mask(clean,"S2_weather_only",ids),
           "all_missing":apply_structured_mask(clean,"S8_no_measurements",ids),
           "noise20_matched":apply_noise(clean,scales,.2,704,ids),
           "combined_missing_noise":apply_combined(clean,stats,705,ids,noise_multiplier=.1,missing_rate=.2,mechanism="MCAR"),
           "noise20_misspecified":apply_noise(clean,scales,.2,706,ids,assumed_multiplier=.1)}
    return out, scales


def main():
    cfg = yaml.safe_load((P2 / "configs/corruption.yaml").read_text())
    gaussian_cfg = yaml.safe_load((P2 / "configs/gaussian.yaml").read_text())
    if tuple(float(v) for v in gaussian_cfg["shrinkage_candidates"]) != SHRINKAGE:
        raise ValueError("Configured shrinkage grid differs from the predeclared selection grid")
    frame, fit_ids, dev_ids = _load_inputs(P2 / "data/Crop_recommendation.csv")
    fit_x = frame.iloc[fit_ids][FEATURES].reset_index(drop=True)
    fit_y = frame.iloc[fit_ids].label.reset_index(drop=True)
    dev_x = frame.iloc[dev_ids][FEATURES].reset_index(drop=True)
    dev_y = frame.iloc[dev_ids].label.to_numpy()
    selected, clean_selected, cv_rows, cv_aggregate, cv_scenarios = select_shrinkage(
        fit_x, fit_y, fit_ids, folds=gaussian_cfg["cv_folds"], seed=cfg["seed"])
    out = P2 / "results/gaussian"
    out.mkdir(parents=True, exist_ok=True)
    cv_rows.to_csv(out / "shrinkage_cv_fold_scenarios.csv", index=False)
    cv_aggregate.to_csv(out / "shrinkage_cv_objective.csv", index=False)
    cv_scenarios.to_csv(out / "shrinkage_cv_scenario_summary.csv", index=False)
    clean_summary = (cv_rows[cv_rows.scenario == "clean"].groupby("shrinkage", as_index=False)
                     .macro_f1.mean().rename(columns={"macro_f1":"clean_macro_f1"}))
    clean_summary.to_csv(out / "shrinkage_cv_clean_only_sensitivity.csv", index=False)
    models = model_factories(selected)
    # M0 is deliberately a frozen historical metric/config reference, not refitted.
    historical = pd.read_csv(ROOT / "outputs/metrics_table.csv")
    old = historical[historical.model == "EGNB"].iloc[0].to_dict()
    write_json(out / "M0_historical_reference.json", {
        "model_id":"M0", "model":"Phase 1 EGNB historical reference", "source":"outputs/metrics_table.csv",
        "recorded_metrics":old, "used_for_prediction":False,
        "warning":"Phase 1 historical test metrics are reference-only; no fresh Prompt 03 prediction on test records."})
    final_models = {}
    for name, model in models.items():
        if name == "M7_full_marginal":
            model.shrinkage = selected
        if name == "M8_noise_aware":
            model.shrinkage = selected
        model.fit(fit_x, fit_y)
        final_models[name] = model
    joblib.dump(final_models, out / "fitted_models.joblib")
    write_json(out / "model_config.json", {
        "models": ["M0 historical EGNB", *final_models.keys()],
        "feature_order":FEATURES, "class_order":list(final_models["M7_full_marginal"].classes_),
        "fit_row_count":len(fit_ids), "development_row_count":len(dev_ids),
        "calibration_test_predictions":False, "selected_shrinkage":selected,
        "clean_only_sensitivity_shrinkage":clean_selected,
        "objective":SELECTION_OBJECTIVE,
        "covariance_formula":"(1-lambda)*Sigma + lambda*diag(Sigma) + epsilon*I; population covariance (ddof=0)",
        "jitter":1e-8,
        "noise_assumption":"Independent additive Gaussian errors; M8 receives assumed variance in original units and scales by fitted feature scale squared. Injected variance is never sent to prediction.",
        "scenarios_are":"47 simulated conditions from Prompt 02, not independent collected agricultural datasets."})
    # Export fitted means/covariances and diagnostics as machine-readable artifacts.
    rows, diagnostic = [], []
    for model_id in ("M4_GNB_marginal", "M7_full_marginal", "M8_noise_aware"):
        model = final_models[model_id]
        for c, label in enumerate(model.classes_):
            for i, feature_i in enumerate(FEATURES):
                rows.append({"model_id":model_id,"class":label,"feature":feature_i,
                             "mean_standardized":model.means_[c,i],"scale_mean":model.scale_mean_[i],"scale":model.scale_[i]})
            for i, fi in enumerate(FEATURES):
                for j, fj in enumerate(FEATURES):
                    diagnostic.append({"model_id":model_id,"class":label,"feature_i":fi,"feature_j":fj,
                                       "covariance_standardized":model.covariances_[c,i,j]})
    pd.DataFrame(rows).to_csv(out / "class_means.csv", index=False)
    pd.DataFrame(diagnostic).to_csv(out / "class_covariances.csv", index=False)
    diagnostics = []
    for model_id in ("M4_GNB_marginal", "M7_full_marginal", "M8_noise_aware"):
        for item in final_models[model_id].diagnostics():
            diagnostics.append({"model_id":model_id, **item})
    pd.DataFrame(diagnostics).to_csv(out / "covariance_diagnostics.csv", index=False)
    # Representative learned class-covariance heatmaps, measured on fit rows.
    chosen_classes = ["rice", "maize", "chickpea"]
    fig, axes = plt.subplots(1, len(chosen_classes), figsize=(13, 4))
    full = final_models["M7_full_marginal"]
    for ax, label in zip(axes, chosen_classes):
        index = list(full.classes_).index(label)
        cov = full.covariances_[index]
        std = np.sqrt(np.diag(cov)); corr = cov / np.outer(std, std)
        im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_title(f"{label}: fit-only correlation")
        ax.set_xticks(range(7), FEATURES, rotation=90); ax.set_yticks(range(7), FEATURES)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=.75); fig.suptitle("Learned correlations (fitting records only)")
    fig.tight_layout(); fig.savefig(out / "learned_covariance_heatmaps.png", dpi=160); plt.close(fig)
    # Development-only smoke scenarios. Gold labels join only after prediction.
    smoke, fit_scales = _generate_smoke_scenarios(dev_x, dev_ids, fit_x)
    predictions, metrics = [], []
    for scenario_id, result in smoke.items():
        X = dev_x if result is None else result.observed
        for model_id, model in final_models.items():
            # The non-noise-aware models ignore assumed error variances. M8 uses
            # only the provided assumed-variance column from the scenario result.
            pred, proba = _predict(model_id, model, X, result)
            metrics.append({"scope":"development smoke only","simulated":scenario_id != "clean",
                            "scenario_id":scenario_id,"model_id":model_id,
                            "accuracy":accuracy_score(dev_y,pred),
                            "macro_f1":f1_score(dev_y,pred,average="macro",zero_division=0),
                            "log_loss":log_loss(dev_y,proba,labels=model.classes_),
                            "rows":len(dev_ids)})
            for rid, yhat in zip(dev_ids, pred):
                predictions.append({"row_id":rid,"scenario_id":scenario_id,"model_id":model_id,
                                    "prediction":yhat,"simulated":scenario_id != "clean"})
    pd.DataFrame(metrics).to_csv(out / "development_smoke_metrics.csv", index=False)
    pd.DataFrame(predictions).to_csv(out / "development_smoke_predictions.csv", index=False)
    # Verify probabilities and report actual off-diagonal strength without a claim of benefit.
    corr_strength = pd.DataFrame([d for d in diagnostics if d["model_id"] == "M7_full_marginal"])
    summary = {"selected_shrinkage":selected,"clean_only_selected_shrinkage":clean_selected,
               "mean_abs_offdiag_correlation":float(corr_strength.mean_abs_offdiag_correlation.mean()),
               "off_diagonal_correlation_interpretation":"substantial" if corr_strength.mean_abs_offdiag_correlation.mean() >= .20 else "weak",
               "smoke_scenarios":list(smoke),"smoke_rows_per_scenario":len(dev_ids),
               "simulated_corruption_scenarios_are_independent_datasets":False,
               "calibration_and_locked_test_used":False}
    write_json(out / "verification_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
