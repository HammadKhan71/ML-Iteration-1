"""Dataset provenance, fixed splits and development-only benchmark audit."""
import hashlib
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.metrics import accuracy_score, f1_score, ConfusionMatrixDisplay
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def load_verified(csv_path, audit):
    if digest(csv_path) != audit["sha256"]:
        raise ValueError("CSV checksum differs from Phase 1. Saved positional indices cannot be used.")
    frame = pd.read_csv(csv_path)
    if list(frame.columns) != FEATURES + ["label"]:
        raise ValueError("Unexpected dataset schema or column order")
    values = frame[FEATURES].to_numpy(dtype=float)
    if not np.isfinite(values).all() or frame.label.isna().any():
        raise ValueError("Dataset contains missing or nonfinite values")
    if len(frame) != audit["shape"]["rows"]:
        raise ValueError("Unexpected dataset row count")
    if frame.label.value_counts().to_dict() != audit["class_counts"]:
        raise ValueError("Class labels or counts differ from Phase 1")
    return frame


def validate_partitions(parts, size):
    joined = []
    for indices in parts.values():
        if any(type(i) is not int for i in indices):
            raise ValueError("Partition indices must be integers")
        joined.extend(indices)
    if len(joined) != size or sorted(joined) != list(range(size)):
        raise ValueError("Partitions must be disjoint, exhaustive and in bounds")


def make_splits(labels, historical, config):
    train = historical["train_indices"]
    test = historical["test_indices"]
    validate_partitions({"train": train, "test": test}, len(labels))
    if len(test) != config["test_rows"] or len(train) != sum(
        config[k] for k in ["fit_rows", "policy_rows", "calibration_rows"]
    ):
        raise ValueError("Historical split sizes differ from configured sizes")
    seed = config["seed"]
    development, calibration = train_test_split(
        train, test_size=config["calibration_rows"], stratify=labels.iloc[train], random_state=seed
    )
    fit, policy = train_test_split(
        development, test_size=config["policy_rows"], stratify=labels.iloc[development], random_state=seed
    )
    parts = {"fit": fit, "policy": policy, "calibration": calibration, "test": test}
    validate_partitions(parts, len(labels))
    # The source split is balanced, so preserve exact class quotas in every partition.
    for name, indices in parts.items():
        counts = labels.iloc[indices].value_counts()
        if len(counts) != labels.nunique() or counts.nunique() != 1:
            raise ValueError(f"Unbalanced stratification in {name}")
    return parts


def baseline_models(smoothing):
    return {"EGNB": make_pipeline(StandardScaler(), GaussianNB(var_smoothing=smoothing)),
            "PlainGNB": GaussianNB()}


def run_audit(frame, parts, config, smoothing, output):
    output.mkdir(parents=True, exist_ok=True)
    x, y = frame[FEATURES], frame.label
    fit_x, fit_y = x.iloc[parts["fit"]], y.iloc[parts["fit"]]
    scaled = StandardScaler().fit(fit_x).transform(x)
    distances = pdist(scaled)
    rows, cols = np.triu_indices(len(frame), 1)
    selected = distances <= config["near_duplicate_distance"]
    group = {i: name for name, indices in parts.items() for i in indices}
    near = pd.DataFrame({"row_a": rows[selected], "row_b": cols[selected], "distance": distances[selected]})
    near["cross_partition"] = [group[a] != group[b] for a, b in zip(near.row_a, near.row_b)]
    near.to_csv(output / "near_duplicates.csv", index=False)
    write_json(output / "dataset_audit.json", {
        "rows": len(frame), "features": FEATURES, "class_counts": y.value_counts().to_dict(),
        "nulls": int(frame.isna().sum().sum()), "duplicates": int(frame.duplicated().sum()),
        "near_duplicate_threshold": config["near_duplicate_distance"],
        "distance_units": "Euclidean distance after fit-only standardization",
        "near_duplicate_pairs": len(near), "cross_partition_pairs": int(near.cross_partition.sum()),
    })
    correlations = []
    fig, axes = plt.subplots(4, 6, figsize=(19, 12))
    for ax, (label, subset) in zip(axes.flat, frame.iloc[parts["fit"]].groupby("label")):
        corr = subset[FEATURES].corr()
        ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_title(label)
        ax.set_xticks(range(7), FEATURES, rotation=90, fontsize=6)
        ax.set_yticks(range(7), FEATURES, fontsize=6)
        correlations.append(corr.assign(crop=label, feature=FEATURES))
    for ax in axes.flat[len(correlations):]:
        ax.set_visible(False)
    fig.suptitle("Within-class correlations on fitting records")
    fig.tight_layout()
    fig.savefig(output / "class_correlations.png", dpi=150)
    plt.close(fig)
    pd.concat(correlations).to_csv(output / "class_correlations.csv", index=False)
    fit_x.assign(label=fit_y).boxplot(column=FEATURES, rot=45, figsize=(10, 5))
    plt.title("Feature distributions on fitting records (original units)")
    plt.tight_layout()
    plt.savefig(output / "feature_distributions.png")
    plt.close()
    cv = StratifiedKFold(config["folds"], shuffle=True, random_state=config["seed"])
    subset_rows = []
    for count in range(1, 8):
        for features in itertools.combinations(FEATURES, count):
            scores = cross_validate(baseline_models(smoothing)["EGNB"], fit_x[list(features)], fit_y,
                                    cv=cv, scoring=["accuracy", "f1_macro"])
            subset_rows.append({"features": ",".join(features), "count": count,
                                "cv_accuracy": float(scores["test_accuracy"].mean()),
                                "cv_macro_f1": float(scores["test_f1_macro"].mean())})
    pd.DataFrame(subset_rows).to_csv(output / "feature_subsets.csv", index=False)
    sensitivity = []
    for seed in config["development_seeds"]:
        development_cv = StratifiedKFold(config["folds"], shuffle=True, random_state=seed)
        for name, model in baseline_models(smoothing).items():
            scores = cross_validate(model, fit_x, fit_y, cv=development_cv,
                                    scoring=["accuracy", "f1_macro"])
            sensitivity.append({"seed": seed, "model": name,
                                "cv_accuracy": float(scores["test_accuracy"].mean()),
                                "cv_macro_f1": float(scores["test_f1_macro"].mean())})
    pd.DataFrame(sensitivity).to_csv(output / "development_seed_sensitivity.csv", index=False)
    records = []
    protocol = "phase2_development"
    train = parts["fit"]
    for name, model in baseline_models(smoothing).items():
        model.fit(x.iloc[train], y.iloc[train])
        evaluation = parts["policy"]
        prediction = model.predict(x.iloc[evaluation])
        accuracy = accuracy_score(y.iloc[evaluation], prediction)
        f1 = f1_score(y.iloc[evaluation], prediction, average="macro")
        records.append({"protocol": protocol, "model": name, "train_rows": len(train),
                        "evaluation_rows": len(evaluation),
                        "development_accuracy": accuracy, "development_macro_f1": f1})
        ConfusionMatrixDisplay.from_predictions(y.iloc[evaluation], prediction, xticks_rotation=90)
        plt.gcf().set_size_inches(12, 10)
        plt.tight_layout()
        plt.savefig(output / f"confusion_{protocol}_{name}.png")
        plt.close()
    pd.DataFrame(records).to_csv(output / "baseline_metrics.csv", index=False)
