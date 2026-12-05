import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.model_selection import train_test_split

from phase2.src.foundation import FEATURES, digest, load_verified, make_splits, run_audit, validate_partitions

BASE = Path(__file__).resolve().parents[1]


def test_split_contract_and_reproducibility():
    labels = pd.Series(np.repeat([f"crop{i}" for i in range(22)], 100))
    train, test = train_test_split(list(range(2200)), test_size=440, stratify=labels, random_state=42)
    original = {"train_indices": train, "test_indices": test}
    config = yaml.safe_load((BASE / "configs/foundation.yaml").read_text())
    parts = make_splits(labels, original, config)
    assert parts == make_splits(labels, original, config)
    assert parts["test"] == test
    assert {k: len(v) for k, v in parts.items()} == {"fit": 990, "policy": 242, "calibration": 528, "test": 440}
    assert all(labels.iloc[v].value_counts().nunique() == 1 for v in parts.values())


@pytest.mark.parametrize("parts", [{"a": [0, 0], "b": [2]}, {"a": [-1, 1, 2]}, {"a": [0, 1]}, {"a": [0., 1, 2]}])
def test_reject_invalid_partitions(parts):
    with pytest.raises(ValueError):
        validate_partitions(parts, 3)


def test_provenance_and_row_order(tmp_path):
    path = tmp_path / "fixture.csv"
    frame = pd.DataFrame(np.arange(21).reshape(3, 7), columns=FEATURES).assign(label=["a", "b", "c"])
    frame.to_csv(path, index=False)
    audit = {"sha256": digest(path), "shape": {"rows": 3}, "class_counts": frame.label.value_counts().to_dict()}
    pd.testing.assert_frame_equal(load_verified(path, audit), frame)
    frame.iloc[::-1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="checksum"):
        load_verified(path, audit)


def test_historical_split_overlap_rejected():
    labels = pd.Series(np.repeat([f"crop{i}" for i in range(22)], 100))
    config = yaml.safe_load((BASE / "configs/foundation.yaml").read_text())
    historical = {"train_indices": list(range(1760)), "test_indices": list(range(440))}
    with pytest.raises(ValueError, match="disjoint"):
        make_splits(labels, historical, config)


def test_audit_output_pipeline_with_synthetic_data(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(rng.normal(size=(40, 7)), columns=FEATURES)
    frame["label"] = ["a", "b"] * 20
    parts = {"fit": list(range(20)), "policy": list(range(20, 24)),
             "calibration": list(range(24, 30)), "test": list(range(30, 40))}
    historical = {"train_indices": list(range(30)), "test_indices": parts["test"]}
    config = {"seed": 42, "folds": 2, "development_seeds": [42], "near_duplicate_distance": .05}
    from phase2.src import foundation
    original_factory = foundation.baseline_models
    evaluation_calls = []

    def guarded_models(smoothing):
        models = original_factory(smoothing)
        for model in models.values():
            original_predict = model.predict

            def predict_development(values, predict=original_predict):
                assert values.index.tolist() == parts["policy"]
                evaluation_calls.append(values.index.tolist())
                return predict(values)

            model.predict = predict_development
        return models

    monkeypatch.setattr(foundation, "baseline_models", guarded_models)
    run_audit(frame, parts, config, 1e-8, tmp_path)
    assert evaluation_calls == [parts["policy"], parts["policy"]]
    assert len(pd.read_csv(tmp_path / "feature_subsets.csv")) == 127
    metrics = pd.read_csv(tmp_path / "baseline_metrics.csv")
    assert len(metrics) == 2
    assert metrics.evaluation_rows.tolist() == [4, 4]
    assert json.loads((tmp_path / "dataset_audit.json").read_text())["rows"] == 40
    assert len(list(tmp_path.glob("confusion_*.png"))) == 2
