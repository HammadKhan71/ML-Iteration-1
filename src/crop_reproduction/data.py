from __future__ import annotations
import hashlib, json, logging, pathlib
from datetime import datetime, timezone
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET_COLUMN = "label"
ALL_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]
EXPECTED_ROWS = 2200
EXPECTED_CLASSES = 22

FEATURE_RANGES = {
    "N":           (0.0,   150.0),
    "P":           (5.0,   145.0),
    "K":           (5.0,   205.0),
    "temperature": (8.0,    44.0),
    "humidity":   (14.0,   100.0),
    "ph":          (3.5,    10.0),
    "rainfall":   (20.0,   300.0),
}

def sha256_of_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def load_dataset(csv_path):
    csv_path = pathlib.Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            "Dataset not found at " + str(csv_path) + ".\n"
            "Download Crop_recommendation.csv from:\n"
            "  https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset\n"
            "Place it at data/raw/Crop_recommendation.csv or the project root."
        )
    df = pd.read_csv(csv_path)
    logger.info("Loaded %d rows from %s", len(df), csv_path)
    missing = [c for c in ALL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Missing expected columns: " + str(missing))
    df = df[ALL_COLUMNS].copy()
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(str).str.strip().str.lower()
    return df

def audit_dataset(df, csv_path, output_path=None):
    csv_path = pathlib.Path(csv_path)
    sha = sha256_of_file(csv_path)
    audit = {
        "audit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_file": str(csv_path),
        "sha256": sha,
        "shape": {"rows": int(len(df)), "columns": int(len(df.columns))},
        "columns": df.columns.tolist(),
        "row_count_matches_paper": len(df) == EXPECTED_ROWS,
        "row_count_note": ("Row count matches paper (%d)" % EXPECTED_ROWS)
            if len(df) == EXPECTED_ROWS
            else ("Expected %d, found %d" % (EXPECTED_ROWS, len(df))),
        "null_counts": {k: int(v) for k, v in df.isnull().sum().to_dict().items()},
        "total_nulls": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }
    class_counts = df[TARGET_COLUMN].value_counts().to_dict()
    audit["class_counts"] = {k: int(v) for k, v in class_counts.items()}
    audit["num_classes"] = len(class_counts)
    audit["num_classes_matches_paper"] = len(class_counts) == EXPECTED_CLASSES
    audit["balanced_classes"] = len(set(class_counts.values())) == 1

    feature_stats = {}
    out_of_range = {}
    for col in FEATURE_COLUMNS:
        s = df[col]
        feature_stats[col] = {
            "mean": float(s.mean()), "std": float(s.std()),
            "min": float(s.min()), "p25": float(s.quantile(0.25)),
            "p50": float(s.quantile(0.50)), "p75": float(s.quantile(0.75)),
            "max": float(s.max()),
        }
        lo, hi = FEATURE_RANGES[col]
        n_out = int(((s < lo) | (s > hi)).sum())
        if n_out:
            out_of_range[col] = {"expected_range": [lo, hi], "out_of_range_count": n_out}
    audit["feature_statistics"] = feature_stats
    audit["out_of_range_values"] = out_of_range
    audit["dtypes"] = {col: str(df[col].dtype) for col in df.columns}

    print("=" * 60)
    print("DATASET AUDIT SUMMARY")
    print("=" * 60)
    print("File:          " + csv_path.name)
    print("SHA-256:       " + sha[:20] + "...")
    print("Shape:         %d rows x %d columns" % (len(df), len(df.columns)))
    print("Nulls:         " + str(audit["total_nulls"]))
    print("Duplicates:    " + str(audit["duplicate_rows"]))
    print("Classes:       " + str(len(class_counts)) + "  (paper expects 22)")
    print("Balanced:      " + str(audit["balanced_classes"]))
    if out_of_range:
        print("Out-of-range:  " + str(list(out_of_range.keys())))
    else:
        print("Out-of-range:  none detected")
    print("=" * 60)

    if output_path is not None:
        output_path = pathlib.Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(audit, fh, indent=2)
        print("Audit saved -> " + str(output_path))
    return audit

def get_X_y(df):
    return df[FEATURE_COLUMNS].copy(), df[TARGET_COLUMN].copy()

def sorted_class_names(y):
    return sorted(y.unique().tolist())
