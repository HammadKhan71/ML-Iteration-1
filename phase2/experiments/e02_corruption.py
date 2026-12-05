"""Generate deterministic Prompt 02 simulated corruption artifacts on development rows."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from phase2.src.corruption import (
    CLIMATE_SHIFTS, FEATURES, MISSING_RATES, NOISE_MULTIPLIERS, STRUCTURED_MASKS,
    apply_climate_shift, apply_combined, apply_mar, apply_mcar, apply_mnar,
    apply_noise, apply_structured_mask, fit_feature_statistics, fit_noise_scales,
)
from phase2.src.foundation import load_verified, write_json

ROOT = Path(__file__).resolve().parents[2]
PHASE2 = ROOT / "phase2"


def save_result(result, scenario_id, labels, observed_rows, masks, hidden_rows, label_rows, summaries, noise_rows):
    n = len(result.row_ids)
    ids = pd.DataFrame({"row_id": result.row_ids, "scenario_id": scenario_id, "simulated": True})
    observed_rows.append(pd.concat([ids, result.observed.reset_index(drop=True)], axis=1))
    masks.append(pd.concat([ids[["row_id", "scenario_id"]], result.observation_mask.reset_index(drop=True)], axis=1))
    hidden_rows.append(pd.concat([ids[["row_id", "scenario_id"]], result.hidden_original.reset_index(drop=True)], axis=1))
    label_rows.append(pd.DataFrame({"row_id":result.row_ids, "scenario_id":scenario_id,
                                    "label":labels.to_numpy(), "simulated":True}))
    measured = result.injected_noise_variance
    assumed = result.assumed_noise_variance
    for feature in FEATURES:
        residual = result.observed[feature] - result.hidden_original[feature]
        noise_rows.append({"scenario_id":scenario_id, "row_id":None,
                           "feature":feature, "injected_variance":float(measured[feature]),
                           "assumed_variance":float(assumed[feature]),
                           "measured_development_variance":float(residual.var()),
                           "simulated":True})
    target = result.metadata.get("missing_rate_target", 0.0)
    realized = 1 - result.observation_mask.mean()
    for feature in FEATURES:
        summaries.append({"scenario_id":scenario_id, "mechanism":result.metadata["mechanism"],
                          "feature":feature, "target_missing_rate":target,
                          "realized_missing_rate":float(1-result.observation_mask[feature].mean()),
                          "simulated":True, "seed":result.metadata.get("seed")})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=PHASE2 / "data/Crop_recommendation.csv")
    args = parser.parse_args()
    cfg = yaml.safe_load((PHASE2 / "configs/corruption.yaml").read_text())
    manifest = json.loads((PHASE2 / "data/splits/foundation.json").read_text())
    parts = manifest["partitions"]
    if (len(parts["fit"]) != 990 or len(parts["policy"]) != 242 or
            len(parts["calibration"]) != 528 or len(parts["test"]) != 440):
        raise ValueError("Foundation split sizes do not match the locked protocol")
    if set(parts["policy"]) & (set(parts["calibration"]) | set(parts["test"])):
        raise ValueError("Development scenario rows overlap calibration or locked test")
    audit = json.loads((ROOT / "outputs/data_audit.json").read_text())
    frame = load_verified(args.csv, audit)
    fit = frame.iloc[parts["fit"]][FEATURES].copy()
    dev_ids = parts["policy"]
    dev = frame.iloc[dev_ids][FEATURES].copy().reset_index(drop=True)
    labels = frame.iloc[dev_ids]["label"].reset_index(drop=True)
    stats = fit_feature_statistics(fit)
    scales = fit_noise_scales(fit)
    observed_rows, masks, hidden_rows, label_rows, summaries, noise_rows = [], [], [], [], [], []

    for seed in cfg["scenario_seeds"]:
        for mechanism, function in (("MCAR", apply_mcar), ("MAR", apply_mar), ("MNAR", apply_mnar)):
            for rate in MISSING_RATES:
                scenario = f"{mechanism}_m{int(rate*100):02d}_seed{seed}"
                if mechanism == "MCAR":
                    result = function(dev, rate, seed, dev_ids, fit_scales=scales)
                else:
                    result = function(dev, rate, seed, dev_ids, fit_stats=stats)
                save_result(result, scenario, labels, observed_rows, masks, hidden_rows, label_rows, summaries, noise_rows)
        for multiplier in NOISE_MULTIPLIERS:
            scenario = f"noise_{int(multiplier*100):02d}_seed{seed}"
            result = apply_noise(dev, scales, multiplier, seed, dev_ids,
                                 assumed_multiplier=multiplier * 0.5 if multiplier else 0.0)
            save_result(result, scenario, labels, observed_rows, masks, hidden_rows, label_rows, summaries, noise_rows)
        for mask_id in STRUCTURED_MASKS:
            scenario = f"{mask_id}_seed{seed}"
            result = apply_structured_mask(dev, mask_id, dev_ids)
            save_result(result, scenario, labels, observed_rows, masks, hidden_rows, label_rows, summaries, noise_rows)
        for shift_id in CLIMATE_SHIFTS:
            scenario = f"{shift_id}_seed{seed}"
            result = apply_climate_shift(dev, shift_id, dev_ids)
            save_result(result, scenario, labels, observed_rows, masks, hidden_rows, label_rows, summaries, noise_rows)
        combined = [
            ("MCAR", 0.2, 0.1, "temperature_plus_2C"),
            ("MAR", 0.4, 0.2, "rainfall_minus_10pct"),
            ("MNAR", 0.4, 0.3, "humidity_minus_5pp"),
        ]
        for mechanism, rate, noise, shift in combined:
            scenario = f"combined_{mechanism}_m{int(rate*100)}_n{int(noise*100)}_{shift}_seed{seed}"
            result = apply_combined(dev, stats, seed, dev_ids, shift, noise, rate, mechanism,
                                    assumed_multiplier=noise * 0.5,
                                    strength=cfg.get(f"{mechanism.lower()}_strength", 1.0))
            save_result(result, scenario, labels, observed_rows, masks, hidden_rows, label_rows, summaries, noise_rows)

    out = PHASE2 / "results/corruption"
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(observed_rows, ignore_index=True).to_csv(out / "development_observations.csv", index=False)
    pd.concat(masks, ignore_index=True).to_csv(out / "development_masks.csv", index=False)
    pd.concat(hidden_rows, ignore_index=True).to_csv(out / "development_hidden_reference.csv", index=False)
    pd.concat(label_rows, ignore_index=True).to_csv(out / "development_labels_reference.csv", index=False)
    pd.DataFrame(summaries).to_csv(out / "missingness_summary.csv", index=False)
    pd.DataFrame(noise_rows).to_csv(out / "noise_summary.csv", index=False)
    write_json(out / "manifest.json", {
        "status":"complete", "scope":"development only", "partition":"policy",
        "row_ids":dev_ids, "seed_list":cfg["scenario_seeds"],
        "scenario_count":len(observed_rows), "scenario_configuration":cfg,
        "fit_statistics":stats.reset_index(names="feature").to_dict(orient="records"),
        "transformation_order":["climate_shift", "gaussian_noise", "missingness"],
        "hidden_reference_file":"development_hidden_reference.csv",
        "label_reference_file":"development_labels_reference.csv",
        "model_input_file":"development_observations.csv",
        "assumed_noise_policy":"half the injected multiplier for selected noise scenarios; explicitly illustrative simulation",
        "held_out_feature_range_protocol":"separate future protocol requiring its own split; not run here",
        "calibration_and_locked_test_used":False,
        "asserted_partitions":{key:len(value) for key,value in parts.items()},
    })
    _plots(out, dev, pd.concat(observed_rows, ignore_index=True), pd.DataFrame(summaries), pd.DataFrame(noise_rows))


def _plots(out, clean, all_observed, summary, noise):
    mcar = summary[summary.scenario_id.str.startswith("MCAR_")]
    means = mcar.groupby("scenario_id").agg(target=("target_missing_rate", "first"), realized=("realized_missing_rate", "mean"))
    means = means.sort_values("target")
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(means.target, means.realized, "o-", label="Realized across features")
    ax.plot([0, .7], [0, .7], "--", label="Target")
    ax.set(xlabel="Target missingness", ylabel="Realized missingness", title="Simulated MCAR target vs realized")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "target_vs_realized_missingness.png", dpi=150); plt.close(fig)
    by_feature = summary[summary.mechanism.isin(["MCAR", "MAR", "MNAR"])].groupby(["mechanism", "feature"]).realized_missing_rate.mean().unstack(0)
    ax = by_feature.plot.bar(figsize=(10, 5), title="Simulated missingness frequency by feature and mechanism")
    ax.set_ylabel("Mean realized missing rate across configured scenarios"); ax.figure.tight_layout()
    ax.figure.savefig(out / "missingness_by_feature.png", dpi=150); plt.close(ax.figure)
    structured_ids = [f"{x}_seed{42}" for x in STRUCTURED_MASKS]
    structured = all_observed[all_observed.scenario_id.isin(structured_ids)]
    matrix = structured.groupby("scenario_id")[FEATURES].apply(lambda x: x.notna().mean()).reindex(structured_ids)
    fig, ax = plt.subplots(figsize=(11, 5)); ax.imshow(matrix, vmin=0, vmax=1, cmap="Greens", aspect="auto")
    ax.set_xticks(range(len(FEATURES)), FEATURES); ax.set_yticks(range(len(matrix)), [s.replace("_seed42", "") for s in matrix.index])
    ax.set_title("Simulated structured observation masks (green = observed)"); fig.tight_layout()
    fig.savefig(out / "structured_masks.png", dpi=150); plt.close(fig)
    clean_long = clean.melt(var_name="feature", value_name="value")
    noisy = all_observed[all_observed.scenario_id.str.startswith("noise_")]
    noisy = noisy[noisy.scenario_id.isin([f"noise_{m:02d}_seed42" for m in [0, 10, 20, 30, 50]])]
    noisy_long = noisy.melt(id_vars=["scenario_id"], value_vars=FEATURES, var_name="feature", value_name="value")
    noisy_long["condition"] = noisy_long.scenario_id.str.replace("_seed42", "", regex=False)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, feature in zip(axes.flat, FEATURES):
        data = [clean_long.loc[clean_long.feature == feature, "value"].dropna()]
        labels = ["original"]
        for condition, group in noisy_long[noisy_long.feature == feature].groupby("condition", sort=True):
            data.append(group.value.dropna()); labels.append(condition)
        ax.boxplot(data, tick_labels=labels); ax.set_title(feature); ax.tick_params(axis="x", rotation=45)
    for ax in axes.flat[7:]: ax.set_visible(False)
    fig.suptitle("Simulated Gaussian noise: development features"); fig.tight_layout()
    fig.savefig(out / "original_vs_noisy_distributions.png", dpi=150); plt.close(fig)
    ng = noise[noise.scenario_id.str.startswith("noise_")].groupby("scenario_id").agg(
        injected=("injected_variance", "mean"), assumed=("assumed_variance", "mean"),
        measured=("measured_development_variance", "mean"))
    fig, ax = plt.subplots(figsize=(9, 5)); ng.plot.bar(ax=ax, title="Simulated injected, assumed and measured variance (mean over features)")
    ax.set_ylabel("Variance in each feature's original units"); fig.tight_layout()
    fig.savefig(out / "noise_variance_comparison.png", dpi=150); plt.close(fig)
    climate_ids = [f"{s}_seed42" for s in CLIMATE_SHIFTS]
    climate = all_observed[all_observed.scenario_id.isin(climate_ids)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    shift_by_feature = {
        "temperature": "temperature_plus_2C_seed42",
        "humidity": "humidity_minus_5pp_seed42",
        "rainfall": "rainfall_minus_10pct_seed42",
    }
    for ax, feature in zip(axes, ("temperature", "humidity", "rainfall")):
        ax.boxplot([clean[feature], climate.loc[climate.scenario_id == shift_by_feature[feature], feature].dropna()], tick_labels=["original", "shifted"])
        ax.set_title(feature)
    fig.suptitle("Simulated climate shifts on development records"); fig.tight_layout()
    fig.savefig(out / "original_vs_shifted_climate.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
