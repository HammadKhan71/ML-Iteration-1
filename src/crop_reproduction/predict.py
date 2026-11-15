"""Crop prediction CLI using the trained EGNB model.

Usage:
  python -m src.crop_reproduction.predict --N 90 --P 42 --K 43 --temperature 20.88 --humidity 82.0 --ph 6.50 --rainfall 202.9
  python -m src.crop_reproduction.predict --example

Requires all 7 features matching the paper model inputs exactly.
This is a model inference demo, NOT live IoT integration.
"""
from __future__ import annotations
import argparse, json, pathlib, sys
import joblib
import pandas as pd
from .data import FEATURE_COLUMNS, FEATURE_RANGES

MODEL_PATH = pathlib.Path("models/EGNB.joblib")

EXAMPLE_INPUT = {
    "N": 90.0, "P": 42.0, "K": 43.0,
    "temperature": 20.879, "humidity": 82.003,
    "ph": 6.503, "rainfall": 202.936,
}


def validate_inputs(vals):
    for feat, val in vals.items():
        lo, hi = FEATURE_RANGES[feat]
        if not (lo <= val <= hi):
            print("WARNING: %s=%s is outside expected range [%s, %s]" % (feat, val, lo, hi))


def predict_crop(vals, proba=True):
    if not MODEL_PATH.exists():
        sys.exit("ERROR: Model not found at " + str(MODEL_PATH) +
                 ".\nRun the experiment first: python run_experiment.py")
    missing = [f for f in FEATURE_COLUMNS if f not in vals]
    if missing:
        sys.exit("ERROR: Missing required features: " + str(missing))
    validate_inputs(vals)
    X = pd.DataFrame([vals])[FEATURE_COLUMNS]
    model = joblib.load(MODEL_PATH)
    pred = model.predict(X)[0]
    print("\n" + "=" * 50)
    print("  Predicted crop: " + pred.upper())
    print("=" * 50)
    if proba and hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        top5 = sorted(zip(model.classes_, probs), key=lambda x: -x[1])[:5]
        print("\n  Top-5 class probabilities:")
        for cls, p in top5:
            bar = "#" * int(p * 30)
            print("    %-15s %6.2f%%  %s" % (cls, p * 100, bar))
    print()
    return pred


def build_parser():
    p = argparse.ArgumentParser(
        description="Crop recommendation inference via trained EGNB model.")
    for feat in FEATURE_COLUMNS:
        p.add_argument("--" + feat, type=float, default=None,
                       help=feat + " value (example: %s)" % EXAMPLE_INPUT[feat])
    p.add_argument("--example", action="store_true",
                   help="Run with the documented example input row.")
    p.add_argument("--no-proba", action="store_true",
                   help="Suppress class probabilities in output.")
    return p


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.example:
        vals = EXAMPLE_INPUT.copy()
        print("Using documented example input:")
        print(json.dumps(vals, indent=2))
    else:
        vals = {}
        missing = []
        for feat in FEATURE_COLUMNS:
            v = getattr(args, feat)
            if v is None:
                missing.append("--" + feat)
            else:
                vals[feat] = v
        if missing:
            parser.print_usage()
            sys.exit("\nERROR: Missing required arguments: " + str(missing) +
                     "\nUse --example to run with a sample input.")
    predict_crop(vals, proba=not args.no_proba)


if __name__ == "__main__":
    main()
