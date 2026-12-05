"""Prompt 04 development-only robustness study for Contribution 1.

Every condition is simulated from fitting/development rows. A condition is
generated once and the same observation object is sent to each compatible model.
Evaluation labels are joined only after posterior prediction is complete.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from scipy.stats import wilcoxon
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from phase2.src.corruption import (
    CLIMATE_SHIFTS, FEATURES, STRUCTURED_MASKS, CorruptionResult,
    apply_climate_shift, apply_combined, apply_mar, apply_mcar, apply_mnar,
    apply_noise, apply_structured_mask, fit_feature_statistics, fit_noise_scales,
)
from phase2.src.foundation import load_verified
from phase2.src.gaussian import MarginalGaussianClassifier

ROOT = Path(__file__).resolve().parents[2]
P2 = ROOT / "phase2"


def _load_verified_inputs():
    split = json.loads((P2 / "data/splits/foundation.json").read_text())
    partitions = split["partitions"]
    expected = {"fit":990,"policy":242,"calibration":528,"test":440}
    if {k:len(v) for k,v in partitions.items()} != expected:
        raise ValueError("Split manifest differs from the verified foundation protocol")
    if set(partitions["fit"]) & (set(partitions["policy"]) | set(partitions["calibration"]) | set(partitions["test"])):
        raise ValueError("Fit partition overlaps a held-out partition")
    if set(partitions["policy"]) & (set(partitions["calibration"]) | set(partitions["test"])):
        raise ValueError("Development partition overlaps final calibration or locked test")
    audit = json.loads((ROOT / "outputs/data_audit.json").read_text())
    frame = load_verified(P2 / "data/Crop_recommendation.csv", audit)
    fit = frame.iloc[partitions["fit"]]
    dev = frame.iloc[partitions["policy"]]
    return partitions, fit[FEATURES].reset_index(drop=True), fit.label.reset_index(drop=True), \
        dev[FEATURES].reset_index(drop=True), dev.label.reset_index(drop=True)


def _set_assumed_noise(result, fit_scales, multiplier):
    assumed = pd.Series(np.square(fit_scales.loc[FEATURES].to_numpy() * multiplier), index=FEATURES)
    return replace(result, assumed_noise_variance=assumed)


def _make_heterogeneous_noise(frame, fit_scales, row_ids, seed, base_multiplier, factors):
    rng = np.random.default_rng(seed)
    sigmas = fit_scales.loc[FEATURES].to_numpy() * base_multiplier * np.asarray(factors)
    injected = pd.Series(np.square(sigmas), index=FEATURES)
    noise = rng.normal(0.0, sigmas, size=frame.shape)
    observed = frame + noise
    mask = pd.DataFrame(True, index=frame.index, columns=FEATURES)
    return CorruptionResult(np.asarray(row_ids), observed, mask, frame.copy(), injected,
                            injected.copy(), {"mechanism":"heterogeneous additive Gaussian noise",
                            "noise_multiplier":base_multiplier,"feature_factors":list(factors),
                            "seed":seed,"simulated":True})


def _apply_shifts(frame, shifts, row_ids):
    shifted = frame.copy(deep=True)
    for shift_id in shifts:
        for feature, delta in CLIMATE_SHIFTS[shift_id].items():
            if feature == "rainfall":
                shifted[feature] *= 1 + delta
            else:
                shifted[feature] += delta
    mask = pd.DataFrame(True, index=frame.index, columns=FEATURES)
    zeros = pd.Series(0.0, index=FEATURES)
    return CorruptionResult(np.asarray(row_ids), shifted, mask, frame.copy(), zeros, zeros,
                            {"mechanism":"combined synthetic climate shift", "shift_ids":list(shifts),
                             "simulated":True})


def _obs_hash(result):
    h = hashlib.sha256()
    h.update(result.observed.loc[:, FEATURES].to_numpy(dtype=np.float64).tobytes())
    h.update(result.observation_mask.loc[:, FEATURES].to_numpy(dtype=np.uint8).tobytes())
    return h.hexdigest()


def _predict_proba(model_id, model, result):
    X = result.observed.loc[:, FEATURES]
    if isinstance(model, MarginalGaussianClassifier):
        noise = result.assumed_noise_variance.loc[FEATURES].to_numpy() if model_id == "M8_noise_aware" else None
        return model.predict_proba(X, result.observation_mask.to_numpy(dtype=bool), noise)
    return model.predict_proba(X)


def _one_hot(codes, n_classes):
    y = np.asarray(codes, dtype=int)
    out = np.zeros((len(y), n_classes), dtype=np.float64)
    out[np.arange(len(y)), y] = 1.0
    return out


def _evaluate_condition(experiment, scenario_id, seed, result, models, classes,
                        y_true, row_ids, metrics, class_metrics, outcomes,
                        paired_cache, input_rows, missingness_rows):
    """Evaluate one shared corruption. Models never receive y_true or hidden reference."""
    obs_hash = _obs_hash(result)
    mask = result.observation_mask.loc[:, FEATURES].to_numpy(dtype=bool)
    observed_count = mask.sum(axis=1)
    y_codes = pd.Categorical(y_true, categories=classes, ordered=True).codes
    probability_by_model = {}
    for model_id, model in models.items():
        start = time.perf_counter()
        prob = _predict_proba(model_id, model, result)
        elapsed = time.perf_counter() - start
        if prob.shape != (len(y_true), len(classes)) or not np.isfinite(prob).all():
            raise ValueError(f"Invalid posterior output for {model_id} / {scenario_id}")
        prob = np.clip(prob, 1e-15, 1.0)
        prob /= prob.sum(axis=1, keepdims=True)
        pred_codes = prob.argmax(axis=1)
        pred_labels = np.asarray(classes, dtype=object)[pred_codes]
        probability_by_model[model_id] = pred_codes.astype(np.uint8)
        paired_cache[(experiment, scenario_id, model_id)].append(pred_codes.astype(np.uint8))
        metrics.append({"experiment":experiment,"scenario_id":scenario_id,"seed":seed,
                        "model_id":model_id,"accuracy":accuracy_score(y_true,pred_labels),
                        "precision_macro":precision_score(y_true,pred_labels,labels=classes,average="macro",zero_division=0),
                        "recall_macro":recall_score(y_true,pred_labels,labels=classes,average="macro",zero_division=0),
                        "macro_f1":f1_score(y_true,pred_labels,labels=classes,average="macro",zero_division=0),
                        "negative_log_likelihood":float(-np.log(prob[np.arange(len(y_codes)),y_codes]).mean()),
                        "brier_score_multiclass_sum":float(np.square(prob-_one_hot(y_codes,len(classes))).sum(axis=1).mean()),
                        "prediction_runtime_seconds":elapsed,"rows":len(y_true),
                        "observed_features_mean":float(observed_count.mean()),"observation_sha256":obs_hash,
                        "partition":"policy_development","simulated":bool(result.metadata.get("simulated",True))})
        per_recall = recall_score(y_true,pred_labels,labels=classes,average=None,zero_division=0)
        for cls, support, value in zip(classes, pd.Series(y_true).value_counts().reindex(classes,fill_value=0), per_recall):
            class_metrics.append({"experiment":experiment,"scenario_id":scenario_id,"seed":seed,
                                  "model_id":model_id,"crop_class":cls,"recall":float(value),"support":int(support)})
        rows = pd.DataFrame({"row_id":row_ids,"scenario_id":scenario_id,"seed":seed,
                             "experiment":experiment,"model_id":model_id,
                             "true_label":y_true,"true_class_code":y_codes,
                             "predicted_label":pred_labels,"predicted_class_code":pred_codes,
                             "observed_feature_count":observed_count,
                             "observation_sha256":obs_hash,"simulated":bool(result.metadata.get("simulated",True))})
        for j, cls in enumerate(classes):
            rows[f"prob_{cls}"] = prob[:,j]
        for j, feat in enumerate(FEATURES):
            rows[f"observed_{feat}"] = mask[:,j]
        outcomes.append(rows)
    # One copy of each generated observation condition is saved, independent of model count.
    inputs = pd.DataFrame({"row_id":row_ids,"scenario_id":scenario_id,"seed":seed,
                           "experiment":experiment,"observation_sha256":obs_hash,
                           "observed_feature_count":observed_count})
    for j, feat in enumerate(FEATURES):
        inputs[feat] = result.observed[feat].to_numpy()
        inputs[f"observed_{feat}"] = mask[:,j]
        inputs[f"assumed_variance_{feat}"] = result.assumed_noise_variance.loc[feat]
    input_rows.append(inputs)
    meta = result.metadata
    missingness_rows.append({"experiment":experiment,"scenario_id":scenario_id,"seed":seed,
                             "mechanism":meta.get("mechanism"),
                             "target_missing_rate":meta.get("missing_rate_target"),
                             "realized_overall_missing_rate":float(1-mask.mean()),
                             "realized_feature_rates":json.dumps({f:float(1-mask[:,i].mean()) for i,f in enumerate(FEATURES)}),
                             "observed_feature_count_mean":float(observed_count.mean()),
                             "observation_sha256":obs_hash})
    return probability_by_model


def _build_scenario_stream(seed, fit_x, dev_x, dev_ids, cfg, fit_stats, fit_scales):
    """Yield pre-generated results once; conditions are reused across models."""
    for mechanism, fn in (("MCAR",apply_mcar),("MAR",apply_mar),("MNAR",apply_mnar)):
        for rate in cfg["missing_rates"]:
            sid = f"{mechanism}_m{int(round(rate*100)):02d}"
            if mechanism == "MCAR":
                result=fn(dev_x,rate,seed,dev_ids,fit_scales=fit_scales)
            else:
                result=fn(dev_x,rate,seed,dev_ids,fit_stats=fit_stats)
            yield "E2_missingness",sid,result
    for mask_id in cfg["structured_masks"]:
        yield "E2_missingness",mask_id,apply_structured_mask(dev_x,mask_id,dev_ids)
    for mult in cfg["noise_multipliers"]:
        base=apply_noise(dev_x,fit_scales,mult,seed+3000,dev_ids,assumed_multiplier=mult)
        factors=[0.0] if mult==0 else cfg["noise_assumption_factors"]
        names={0.0:"zero",0.5:"under50",1.0:"matched",2.0:"over200"}
        for factor in factors:
            sid=f"noise_n{int(round(mult*100)):02d}_{names[float(factor)]}"
            assumed_mult=mult*float(factor)
            result=_set_assumed_noise(base,fit_scales,assumed_mult)
            yield "E3_noise",sid,result
    hetero=_make_heterogeneous_noise(dev_x,fit_scales,dev_ids,seed+3500,
                                     cfg["heterogeneous_noise_multiplier"],
                                     cfg["heterogeneous_noise_feature_factors"])
    yield "E3_noise","noise_heterogeneous_n20_matched",hetero
    for idx, spec in enumerate(cfg["combined_missing_noise"],1):
        sid=f"combined_{spec['mechanism']}_m{int(spec['missing_rate']*100)}_n{int(spec['noise_multiplier']*100)}"
        result=apply_combined(dev_x,fit_stats,seed+4000+idx,dev_ids,
                              noise_multiplier=spec["noise_multiplier"],
                              missing_rate=spec["missing_rate"],mechanism=spec["mechanism"],
                              assumed_multiplier=spec["noise_multiplier"])
        yield "E3_noise",sid,result
    for shift_id in cfg["climate_shifts"]:
        yield "E4_shift",shift_id,apply_climate_shift(dev_x,shift_id,dev_ids)
    for shift_ids in cfg["combined_climate_shifts"]:
        sid="combined_shift_"+"_and_".join(shift_ids)
        yield "E4_shift",sid,_apply_shifts(dev_x,shift_ids,dev_ids)


def _confusion_components(predictions, y_codes, n_classes):
    n_rows=len(y_codes)
    true_by_row=np.zeros((n_rows,n_classes),dtype=float)
    pred_by_row=np.zeros_like(true_by_row)
    tp_by_row=np.zeros_like(true_by_row)
    for pred in predictions:
        np.add.at(true_by_row,(np.arange(n_rows),y_codes),1)
        np.add.at(pred_by_row,(np.arange(n_rows),pred),1)
        hit=pred==y_codes
        np.add.at(tp_by_row,(np.flatnonzero(hit),y_codes[hit]),1)
    return true_by_row,pred_by_row,tp_by_row


def _macro_f1_from_components(weights,true_by_row,pred_by_row,tp_by_row):
    tp=weights@tp_by_row
    support=weights@true_by_row
    predicted=weights@pred_by_row
    denom=support+predicted
    f=np.divide(2*tp,denom,out=np.zeros_like(tp,dtype=float),where=denom>0)
    return f.mean(axis=-1)


def _paired_bootstrap_for_comparison(pred_a,pred_b,y_codes,n_classes,rng,n_boot=1000):
    n=len(y_codes)
    ta,pa,tpa=_confusion_components(pred_a,y_codes,n_classes)
    tb,pb,tpb=_confusion_components(pred_b,y_codes,n_classes)
    # Each row cluster is resampled once; all of its seed-level corruptions remain together.
    counts=rng.multinomial(n, np.full(n,1/n), size=n_boot)
    fa=_macro_f1_from_components(counts,ta,pa,tpa)
    fb=_macro_f1_from_components(counts,tb,pb,tpb)
    diff=fa-fb
    point=float(_macro_f1_from_components(np.ones(n),ta,pa,tpa)-
                _macro_f1_from_components(np.ones(n),tb,pb,tpb))
    ci=np.quantile(diff,[.025,.975])
    acc_a=np.column_stack(pred_a)==y_codes[:,None]
    acc_b=np.column_stack(pred_b)==y_codes[:,None]
    row_diff=(acc_a.astype(float)-acc_b.astype(float)).mean(axis=1)
    acc_boot=(counts@row_diff)/n
    acc_ci=np.quantile(acc_boot,[.025,.975])
    per_row_a=acc_a.mean(axis=1); per_row_b=acc_b.mean(axis=1)
    if np.allclose(per_row_a,per_row_b):
        p=1.0
    else:
        try: p=float(wilcoxon(per_row_a,per_row_b,zero_method="zsplit").pvalue)
        except ValueError: p=1.0
    return point,float(ci[0]),float(ci[1]),float(acc_ci[0]),float(acc_ci[1]),p


def _holm(p_values):
    p=np.asarray(p_values,dtype=float); order=np.argsort(p); out=np.empty_like(p); running=0.0; m=len(p)
    for rank,idx in enumerate(order):
        running=max(running,(m-rank)*p[idx]); out[idx]=min(1.0,running)
    return out


def _paired_tables(paired_cache, classes, cfg, seed):
    y_codes=pd.Categorical(pd.read_csv(P2/"data/Crop_recommendation.csv").iloc[
        json.loads((P2/"data/splits/foundation.json").read_text())["partitions"]["policy"]].label,
        categories=classes,ordered=True).codes
    comparisons=[]
    # The primary predeclared model pairs are compared for every common condition.
    pairs_by_experiment={
        "E2_missingness":[("M2_EGNB_median","M4_GNB_marginal"),
                           ("M4_GNB_marginal","M7_full_marginal"),
                           ("M7_full_marginal","M8_noise_aware")],
        "E3_noise":[("M4_GNB_marginal","M7_full_marginal"),
                     ("M7_full_marginal","M8_noise_aware")],
        "E4_shift":[("M4_GNB_marginal","M7_full_marginal"),
                     ("M7_full_marginal","M8_noise_aware")],
    }
    rng=np.random.default_rng(cfg["bootstrap_seed"])
    for (experiment,scenario,model_a),pred_a in list(paired_cache.items()):
        if model_a not in {a for a,b in pairs_by_experiment[experiment]}:
            continue
        for a,b in pairs_by_experiment[experiment]:
            if a!=model_a or (experiment,scenario,b) not in paired_cache: continue
            pred_b=paired_cache[(experiment,scenario,b)]
            point,lo,hi,alo,ahi,p=_paired_bootstrap_for_comparison(
                pred_a,pred_b,y_codes,len(classes),rng,cfg["bootstrap_replicates"])
            comparisons.append({"experiment":experiment,"scenario_id":scenario,
                                "model_a":a,"model_b":b,"macro_f1_difference_a_minus_b":point,
                                "macro_f1_ci95_low":lo,"macro_f1_ci95_high":hi,
                                "accuracy_difference_ci95_low":alo,"accuracy_difference_ci95_high":ahi,
                                "wilcoxon_p_clustered_by_row":p,"resampling_unit":"original row_id across all seeds",
                                "unique_original_rows":len(y_codes),"seed_replicates_per_row":len(pred_a)})
    table=pd.DataFrame(comparisons)
    if not table.empty:
        table["holm_adjusted_p"]=_holm(table.wilcoxon_p_clustered_by_row.to_numpy())
    return table


def _correlation_diagnostics(fit_x,fit_y,full_model,out):
    raw_rows=[]; regularized_rows=[]; pair_rows=[]
    for cls in full_model.classes_:
        raw=fit_x.loc[np.asarray(fit_y)==cls,FEATURES].corr().to_numpy()
        idx=list(full_model.classes_).index(cls)
        cov=full_model.covariances_[idx]
        sd=np.sqrt(np.diag(cov)); reg=cov/np.outer(sd,sd)
        for i in range(len(FEATURES)):
            for j in range(i+1,len(FEATURES)):
                pair_rows.append({"crop_class":cls,"feature_a":FEATURES[i],"feature_b":FEATURES[j],
                                  "raw_correlation":float(raw[i,j]),"regularized_correlation":float(reg[i,j])})
        raw_rows.append({"crop_class":cls,"mean_abs_offdiag_raw":float(np.abs(raw-np.diag(np.diag(raw))).sum()/(len(FEATURES)*(len(FEATURES)-1))),
                         "max_abs_offdiag_raw":float(np.abs(raw-np.diag(np.diag(raw))).max()),
                         "mean_abs_offdiag_regularized":float(np.abs(reg-np.diag(np.diag(reg))).sum()/(len(FEATURES)*(len(FEATURES)-1))),
                         "max_abs_offdiag_regularized":float(np.abs(reg-np.diag(np.diag(reg))).max())})
        for tag,matrix in (("raw",raw),("regularized",reg)):
            fig,ax=__import__("matplotlib.pyplot",fromlist=["subplots"]).subplots(figsize=(6,5))
            ax.imshow(matrix,vmin=-1,vmax=1,cmap="coolwarm");ax.set_xticks(range(7),FEATURES,rotation=90);ax.set_yticks(range(7),FEATURES)
            ax.set_title(f"{cls}: {tag} within-class correlations (fit only)");fig.tight_layout()
            fig.savefig(out/f"correlation_{tag}_{cls}.png",dpi=120);__import__("matplotlib.pyplot",fromlist=["close"]).close(fig)
    pd.DataFrame(raw_rows).to_csv(out/"correlation_summary_by_class.csv",index=False)
    pd.DataFrame(pair_rows).to_csv(out/"correlation_feature_pairs_by_class.csv",index=False)
    return pd.DataFrame(raw_rows),pd.DataFrame(pair_rows)


def _run_shrinkage_ablation(fit_x,fit_y,dev_x,dev_y,dev_ids,fit_stats,fit_scales,cfg,seed,classes,out):
    ablation_scenarios={}
    for sid in cfg["ablation_scenarios"]:
        if sid.startswith("MCAR_m"):
            rate=int(sid.split("m")[1])/100
            ablation_scenarios[sid]=apply_mcar(dev_x,rate,seed+900,dev_ids,fit_scales=fit_scales)
        elif sid.startswith("MAR_m"):
            rate=int(sid.split("m")[1])/100
            ablation_scenarios[sid]=apply_mar(dev_x,rate,seed+901,dev_ids,fit_stats=fit_stats)
        elif sid.startswith("MNAR_m"):
            rate=int(sid.split("m")[1])/100
            ablation_scenarios[sid]=apply_mnar(dev_x,rate,seed+902,dev_ids,fit_stats=fit_stats)
        elif sid in STRUCTURED_MASKS:
            ablation_scenarios[sid]=apply_structured_mask(dev_x,sid,dev_ids)
        elif sid=="noise_n20_matched":
            ablation_scenarios[sid]=apply_noise(dev_x,fit_scales,.2,seed+903,dev_ids)
    rows=[]
    for lam in cfg["shrinkage_ablation"]:
        model=MarginalGaussianClassifier("full",shrinkage=float(lam),jitter=1e-8).fit(fit_x,fit_y)
        for sid,result in ablation_scenarios.items():
            prob=model.predict_proba(result.observed,result.observation_mask.to_numpy())
            pred=model.classes_[prob.argmax(1)]
            rows.append({"shrinkage":lam,"scenario_id":sid,
                         "macro_f1":f1_score(dev_y,pred,average="macro",zero_division=0),
                         "accuracy":accuracy_score(dev_y,pred),"rows":len(dev_y),"seed":seed,
                         "fit_rows":len(fit_x),"analysis_only_primary_lambda_unchanged":True})
    pd.DataFrame(rows).to_csv(out/"shrinkage_ablation.csv",index=False)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cfg=yaml.safe_load((P2/"configs/robustness.yaml").read_text())
    partitions,fit_x,fit_y,dev_x,dev_y=_load_verified_inputs()
    classes=np.asarray(sorted(pd.unique(fit_y)))
    models=joblib.load(P2/"results/gaussian/fitted_models.joblib")
    expected_features=json.loads((P2/"results/gaussian/model_config.json").read_text())["feature_order"]
    if expected_features!=FEATURES: raise ValueError("Saved model feature ordering changed")
    if not np.array_equal(models["M7_full_marginal"].classes_,classes): raise ValueError("Class order mismatch")
    for attr in ("means_","covariances_","class_prior_"):
        if not np.array_equal(getattr(models["M7_full_marginal"],attr),getattr(models["M8_noise_aware"],attr)):
            raise ValueError(f"M7 and M8 differ in fitted {attr}; paired E3 comparison is invalid")
    fit_stats=fit_feature_statistics(fit_x);fit_scales=fit_noise_scales(fit_x)
    out=P2/"results/robustness";out.mkdir(parents=True,exist_ok=True)
    (out/"scenario_inputs").mkdir(exist_ok=True)
    (out/"row_outcomes").mkdir(exist_ok=True)
    resolved={**cfg,"resolved_seed_list":cfg["seed_list"],
              "models_used":list(models),"class_order":classes.tolist(),"feature_order":FEATURES,
              "fit_row_count":len(fit_x),"development_row_count":len(dev_x),
              "final_calibration_predictions":False,"locked_test_predictions":False,
              "split_manifest_sha256":hashlib.sha256((P2/"data/splits/foundation.json").read_bytes()).hexdigest(),
              "model_file_sha256":hashlib.sha256((P2/"results/gaussian/fitted_models.joblib").read_bytes()).hexdigest(),
              "interpretation":"All corruptions/shifts are synthetic; not independently collected farms or validated field/climate shift."}
    (out/"resolved_experiment_config.json").write_text(json.dumps(resolved,indent=2))
    all_metrics=[];all_class=[];all_missing=[];all_pairs=defaultdict(list);scenario_hashes={}
    for seed in cfg["seed_list"]:
        metrics=[];class_metrics=[];outcomes_by_experiment=defaultdict(list);inputs_by_experiment=defaultdict(list);missing_rows=[]
        for experiment,sid,result in _build_scenario_stream(seed,fit_x,dev_x,partitions["policy"],cfg,fit_stats,fit_scales):
            scenario_hashes[f"{seed}|{experiment}|{sid}"]=_obs_hash(result)
            active=models
            if experiment=="E2_missingness":
                # Include the two clean-reference baselines in every E2
                # condition so the later shift-degradation table has a clean
                # comparator for every model evaluated under E4 shifts.
                active=models
            predictions=_evaluate_condition(experiment,sid,seed,result,active,classes,dev_y.to_numpy(),
                                            partitions["policy"],metrics,class_metrics,
                                            outcomes_by_experiment[experiment],all_pairs,
                                            inputs_by_experiment[experiment],missing_rows)
        for experiment,items in outcomes_by_experiment.items():
            pd.concat(items,ignore_index=True).to_csv(out/"row_outcomes"/f"{experiment}_seed{seed}.csv.gz",index=False,compression="gzip")
            pd.concat(inputs_by_experiment[experiment],ignore_index=True).to_csv(out/"scenario_inputs"/f"{experiment}_seed{seed}.csv.gz",index=False,compression="gzip")
        pd.DataFrame(metrics).to_csv(out/f"metrics_seed{seed}.csv",index=False)
        pd.DataFrame(class_metrics).to_csv(out/f"per_class_recall_seed{seed}.csv",index=False)
        pd.DataFrame(missing_rows).to_csv(out/f"missingness_realized_seed{seed}.csv",index=False)
        all_metrics.extend(metrics);all_class.extend(class_metrics);all_missing.extend(missing_rows)
        print(f"Completed development seed {seed}: {len(metrics)} model-condition metric rows")
    metrics=pd.DataFrame(all_metrics);classes_df=pd.DataFrame(all_class);missing_df=pd.DataFrame(all_missing)
    metrics.to_csv(out/"metrics_by_scenario_seed.csv",index=False)
    classes_df.to_csv(out/"per_class_recall.csv",index=False)
    missing_df.to_csv(out/"missingness_realized.csv",index=False)
    # Verify every method used the same saved observation/mask hash for each condition.
    if metrics.groupby(["experiment","scenario_id","seed"]).observation_sha256.nunique().max()!=1:
        raise AssertionError("Competing classifiers did not receive identical scenario observations")
    pd.DataFrame([{"scenario_seed_id":k,"observation_sha256":v} for k,v in scenario_hashes.items()]).to_csv(out/"scenario_hashes.csv",index=False)
    scenario_summary=metrics.groupby(["experiment","scenario_id","model_id"],as_index=False).agg(
        accuracy_mean=("accuracy","mean"),accuracy_sd=("accuracy","std"),
        precision_macro_mean=("precision_macro","mean"),recall_macro_mean=("recall_macro","mean"),
        macro_f1_mean=("macro_f1","mean"),macro_f1_sd=("macro_f1","std"),
        nll_mean=("negative_log_likelihood","mean"),brier_mean=("brier_score_multiclass_sum","mean"),
        runtime_mean_seconds=("prediction_runtime_seconds","mean"),observed_features_mean=("observed_features_mean","mean"),
        observation_sha256_count=("observation_sha256","nunique"))
    scenario_summary.to_csv(out/"scenario_summary.csv",index=False)
    conditional=[]
    for path in sorted((out/"row_outcomes").glob("*.csv.gz")):
        frame=pd.read_csv(path,usecols=["experiment","scenario_id","model_id","true_label","predicted_label","observed_feature_count"])
        for keys,group in frame.groupby(["experiment","scenario_id","model_id","observed_feature_count"]):
            e,s,m,count=keys
            conditional.append({"experiment":e,"scenario_id":s,"model_id":m,"observed_feature_count":count,
                                "accuracy":accuracy_score(group.true_label,group.predicted_label),
                                "macro_f1":f1_score(group.true_label,group.predicted_label,average="macro",zero_division=0),
                                "rows":len(group)})
    pd.DataFrame(conditional).to_csv(out/"performance_by_observed_feature_count.csv",index=False)
    comparisons=_paired_tables(all_pairs,classes,cfg,42)
    comparisons.to_csv(out/"paired_comparisons.csv",index=False)
    # Correlation diagnostics and full per-crop raw/regularized correlation heatmaps.
    raw_summary,pair_data=_correlation_diagnostics(fit_x,fit_y,models["M7_full_marginal"],out)
    # Development-only ablation on a small predeclared grid; selected primary lambda remains 0.50.
    _run_shrinkage_ablation(fit_x,fit_y,dev_x,dev_y.to_numpy(),partitions["policy"],fit_stats,fit_scales,cfg,42,classes,out)
    # Shift degradation relative to the clean scenario and class-wise M7-M4 recall differences.
    shift=metrics[metrics.experiment=="E4_shift"]
    shift.to_csv(out/"synthetic_shift_metrics.csv",index=False)
    clean=metrics[(metrics.experiment=="E2_missingness")&(metrics.scenario_id=="MCAR_m00")]
    shift_rows=[]
    for model_id in shift.model_id.unique():
        baseline=clean[clean.model_id==model_id].groupby("seed").macro_f1.mean()
        for sid,group in shift[shift.model_id==model_id].groupby("scenario_id"):
            by_seed=group.set_index("seed").macro_f1
            for sd,value in by_seed.items():
                base=float(baseline.loc[sd]);delta=float(value-base)
                shift_rows.append({"model_id":model_id,"scenario_id":sid,"seed":sd,"clean_macro_f1":base,
                                   "shifted_macro_f1":float(value),"absolute_degradation_pp":100*delta,
                                   "relative_degradation_pct":100*delta/base if base else np.nan})
    pd.DataFrame(shift_rows).to_csv(out/"shift_degradation.csv",index=False)
    class_pair=classes_df[classes_df.experiment.isin(["E2_missingness","E3_noise"])].pivot_table(
        index=["scenario_id","seed","crop_class"],columns="model_id",values="recall").reset_index()
    if {"M4_GNB_marginal","M7_full_marginal"}.issubset(class_pair.columns):
        class_pair["M7_minus_M4_recall"] = class_pair.M7_full_marginal-class_pair.M4_GNB_marginal
        class_pair.to_csv(out/"classwise_m7_vs_m4.csv",index=False)
    # Machine-readable, evidence-led summary. No positive outcome is required.
    e2=metrics[metrics.experiment=="E2_missingness"]
    e3=metrics[metrics.experiment=="E3_noise"]
    mean_diff=lambda df,a,b,col:float(df[df.model_id==a][col].mean()-df[df.model_id==b][col].mean())
    summary={"status":"finalizing","evaluation_partition":"policy/development only",
             "seeds":cfg["seed_list"],"scenario_count_per_seed":int(metrics.groupby("seed").scenario_id.nunique().iloc[0]),
             "locked_calibration_or_test_predictions":False,
             "corruptions_are_independent_collected_datasets":False,
             "M4_minus_M2_E2_mean_macro_f1":mean_diff(e2,"M4_GNB_marginal","M2_EGNB_median","macro_f1"),
             "M7_minus_M4_E2_mean_macro_f1":mean_diff(e2,"M7_full_marginal","M4_GNB_marginal","macro_f1"),
             "M8_minus_M7_E3_mean_macro_f1":mean_diff(e3,"M8_noise_aware","M7_full_marginal","macro_f1"),
             "M8_minus_M7_E3_mean_nll":mean_diff(e3,"M8_noise_aware","M7_full_marginal","negative_log_likelihood"),
             "mean_raw_class_abs_offdiag_correlation":float(raw_summary.mean_abs_offdiag_raw.mean()),
             "max_raw_class_abs_offdiag_correlation":float(raw_summary.max_abs_offdiag_raw.max()),
             "mean_regularized_class_abs_offdiag_correlation":float(raw_summary.mean_abs_offdiag_regularized.mean()),
             "tests_previous_41_regression_suite_expected":True}
    (out/"research_summary.json").write_text(json.dumps(summary,indent=2))
    # Figures are generated only from the saved measured scenario summary.
    _make_figures(scenario_summary,pd.DataFrame(conditional),pd.DataFrame(shift_rows),
                  pd.read_csv(out/"shrinkage_ablation.csv"),comparisons,out)
    _write_hypothesis_assessment(out,metrics,comparisons,pair_data,raw_summary)
    summary["status"]="complete"
    (out/"research_summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


def _make_figures(summary,conditional,shift_degradation,ablation,pairs,out):
    import matplotlib.pyplot as plt
    # Missingness curves (overall and by mechanism), observed feature-count curve,
    # noise curves, shift bars, scenario heatmap, shrinkage and paired differences.
    missing=summary[(summary.experiment=="E2_missingness")&summary.scenario_id.str.contains(r"_m\d+")]
    for metric,ylabel,filename in (("macro_f1_mean","Macro F1","missingness_macro_f1.png"),
                                   ("accuracy_mean","Accuracy","missingness_accuracy.png")):
        fig,ax=plt.subplots(figsize=(8,5))
        for model in ["M2_EGNB_median","M3_EGNB_knn","M4_GNB_marginal","M5_RF_median","M6_HGB_median","M7_full_marginal","M8_noise_aware"]:
            block=missing[missing.model_id==model]
            for mechanism in ("MCAR","MAR","MNAR"):
                part=block[block.scenario_id.str.startswith(mechanism+"_")].copy()
                part["target_rate"]=part.scenario_id.str.extract(r"_m(\d+)")[0].astype(float)/100
                g=part.groupby("target_rate")[metric].mean()
                ax.plot(g.index,g.values,marker="o",alpha=.75,label=f"{model} / {mechanism}")
        ax.set(xlabel="Target missing rate (mechanism-specific)",ylabel=ylabel,title=f"Development simulated missingness: {ylabel}")
        ax.grid(alpha=.2);ax.legend(fontsize=6,ncol=2);fig.tight_layout();fig.savefig(out/filename,dpi=160);plt.close(fig)
    noise=summary[(summary.experiment=="E3_noise")&summary.scenario_id.str.startswith("noise_n")]
    for metric,ylabel,filename in (("macro_f1_mean","Macro F1","noise_macro_f1.png"),
                                   ("nll_mean","Negative log-likelihood","noise_nll.png"),
                                   ("brier_mean","Multiclass Brier score","noise_brier.png")):
        fig,ax=plt.subplots(figsize=(8,5))
        for model in ("M4_GNB_marginal","M7_full_marginal","M8_noise_aware"):
            block=noise[(noise.model_id==model)&noise.scenario_id.str.endswith(("matched","zero"))].copy()
            block["noise"]=block.scenario_id.str.extract(r"noise_n(\d+)")[0].astype(float)/100
            block["assumption"]=block.scenario_id.str.rsplit("_",n=1).str[-1]
            for assumption,part in block.groupby("assumption"):
                g=part.groupby("noise")[metric].mean();ax.plot(g.index,g.values,marker="o",label=f"{model}/{assumption}")
        ax.set(xlabel="Injected Gaussian noise multiplier",ylabel=ylabel,title=f"Simulated measurement noise: {ylabel}")
        ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/filename,dpi=160);plt.close(fig)
    shift=summary[summary.experiment=="E4_shift"]
    if not shift.empty:
        fig,ax=plt.subplots(figsize=(10,5));pivot=shift.pivot(index="scenario_id",columns="model_id",values="macro_f1_mean")
        pivot.plot.bar(ax=ax);ax.set_ylabel("Macro F1");ax.set_title("Development performance under synthetic feature shifts")
        ax.tick_params(axis="x",rotation=35);fig.tight_layout();fig.savefig(out/"synthetic_shift_performance.png",dpi=160);plt.close(fig)
    structured=summary[(summary.experiment=="E2_missingness")&summary.scenario_id.isin(STRUCTURED_MASKS)]
    if not structured.empty:
        p=structured.pivot(index="model_id",columns="scenario_id",values="macro_f1_mean")
        fig,ax=plt.subplots(figsize=(10,6));im=ax.imshow(p,vmin=0,vmax=1,cmap="viridis",aspect="auto")
        ax.set_xticks(range(len(p.columns)),p.columns,rotation=45,ha="right");ax.set_yticks(range(len(p.index)),p.index)
        ax.set_title("Structured observation scenario macro F1");fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(out/"structured_scenario_heatmap.png",dpi=160);plt.close(fig)
    if not ablation.empty:
        fig,ax=plt.subplots(figsize=(8,5));
        for sid,g in ablation.groupby("scenario_id"):
            ax.plot(g.shrinkage,g.macro_f1,marker="o",label=sid)
        ax.set(xlabel="Shrinkage λ",ylabel="Macro F1",title="Fit-only shrinkage ablation on development conditions")
        ax.legend(fontsize=7);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/"shrinkage_ablation.png",dpi=160);plt.close(fig)
    if not conditional.empty:
        fig,ax=plt.subplots(figsize=(8,5));p=conditional[conditional.experiment=="E2_missingness"].groupby(["model_id","observed_feature_count"]).macro_f1.mean().unstack(0)
        p.plot(marker="o",ax=ax);ax.set(xlabel="Observed feature count",ylabel="Macro F1",title="Performance conditional on available feature count")
        ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/"feature_count_performance.png",dpi=160);plt.close(fig)
    if not pairs.empty:
        primary=pairs[pairs.model_a.isin(["M4_GNB_marginal","M7_full_marginal"])].copy()
        if not primary.empty:
            fig,ax=plt.subplots(figsize=(9,5));primary["comparison"]=primary.model_a+" vs "+primary.model_b
            means=primary.groupby("comparison").macro_f1_difference_a_minus_b.mean().sort_values()
            ax.barh(means.index,means.values);ax.axvline(0,color="black",lw=1);ax.set_xlabel("Paired macro F1 difference")
            ax.set_title("M4/M7/M8 paired development comparisons");fig.tight_layout();fig.savefig(out/"paired_model_differences.png",dpi=160);plt.close(fig)


def _write_hypothesis_assessment(out,metrics,comparisons,pairs,raw_summary):
    # Retain condition-specific effect sizes and uncertainty. Qualitative labels
    # are descriptive of development evidence only, never confirmation claims.
    hypotheses=[]
    for label,a,b,experiment,col in [
        ("H1a","M4_GNB_marginal","M2_EGNB_median","E2_missingness","macro_f1"),
        ("H1b","M7_full_marginal","M4_GNB_marginal","E2_missingness","macro_f1"),
        ("H1c","M8_noise_aware","M7_full_marginal","E3_noise","negative_log_likelihood")]:
        block=metrics[metrics.experiment==experiment]
        av=block[block.model_id==a].groupby(["scenario_id","seed"])[col].mean()
        bv=block[block.model_id==b].groupby(["scenario_id","seed"])[col].mean()
        joined=pd.concat([av.rename("a"),bv.rename("b")],axis=1).dropna()
        delta=float((joined.a-joined.b).mean()) if not joined.empty else float("nan")
        if label=="H1c": delta=-delta # lower NLL is better for M8
        evidence="mixed" if joined.empty or abs(delta)<.005 else ("supportive" if delta>0 else "unsupportive")
        hypotheses.append({"hypothesis":label,"comparison":f"{a} vs {b}","metric":col,
                           "mean_directional_effect":delta,"development_evidence":evidence,
                           "conditions":int(joined.index.get_level_values(0).nunique()),
                           "seeds":int(joined.index.get_level_values(1).nunique()) if not joined.empty else 0,
                           "limitations":"Exploratory synthetic development evidence; paired bootstrap details are in paired_comparisons.csv."})
    (out/"hypothesis_assessment.json").write_text(json.dumps(hypotheses,indent=2))


if __name__=="__main__":
    main()
