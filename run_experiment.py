"""run_experiment.py - Top-level entry point for the Phase 1 experiment.

Workflow:
  1. Audits the dataset (schema, nulls, duplicates, class balance)
  2. Runs 5-fold stratified cross-validation on training set
  3. Trains all models on full training set
  4. Evaluates once on the held-out 20% test set
  5. Generates metrics, figures, paper comparison, and run manifest in outputs/

Usage:
  python run_experiment.py
  python run_experiment.py --csv data/raw/Crop_recommendation.csv
  python run_experiment.py --cfg configs/phase1.yaml --csv Crop_recommendation.csv
"""
import argparse
import logging
import pathlib
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)

_CSV_CANDIDATES = [
    pathlib.Path("Crop_recommendation.csv"),
    pathlib.Path("data/raw/Crop_recommendation.csv"),
]


def _find_csv():
    for p in _CSV_CANDIDATES:
        if p.exists():
            return p
    return _CSV_CANDIDATES[1]


def parse_args():
    p = argparse.ArgumentParser(
        description="Run Phase 1 crop recommendation experiment (Sawant et al. 2026).")
    p.add_argument("--cfg", default="configs/phase1.yaml",
                   help="Path to YAML config (default: configs/phase1.yaml)")
    p.add_argument("--csv", default=None,
                   help="Path to Crop_recommendation.csv (auto-detected if omitted)")
    return p.parse_args()


def main():
    args     = parse_args()
    cfg_path = pathlib.Path(args.cfg)
    csv_path = pathlib.Path(args.csv) if args.csv else _find_csv()

    if not cfg_path.exists():
        sys.exit("ERROR: Config not found: " + str(cfg_path))

    from src.crop_reproduction.experiment import CropExperiment
    exp = CropExperiment(cfg_path=cfg_path, csv_path=csv_path)
    exp.run_all()


if __name__ == "__main__":
    main()
