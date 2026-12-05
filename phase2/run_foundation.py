"""Run from repository root with python -m phase2.run_foundation."""
import argparse
import json
from pathlib import Path
import platform

import sklearn
import yaml

from phase2.src.foundation import digest, load_verified, make_splits, run_audit, write_json

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=BASE / "data/Crop_recommendation.csv")
    args = parser.parse_args()
    output = BASE / "results/audit"
    config = yaml.safe_load((BASE / "configs/foundation.yaml").read_text())
    phase1_config = yaml.safe_load((ROOT / "configs/phase1.yaml").read_text())
    audit = json.loads((ROOT / "outputs/data_audit.json").read_text())
    historical = json.loads((ROOT / "outputs/split_indices.json").read_text())
    try:
        frame = load_verified(args.csv, audit)
        parts = make_splits(frame.label, historical, config)
    except (FileNotFoundError, ValueError) as error:
        write_json(output / "status.json", {"status": "blocked", "reason": str(error),
                   "expected_sha256": audit["sha256"], "csv": str(args.csv)})
        parser.exit(1, f"Foundation blocked: {error}\n")
    manifest = {"source_sha256": digest(args.csv), "source": str(args.csv.resolve()),
                "historical_split_sha256": digest(ROOT / "outputs/split_indices.json"),
                "config": config, "partitions": parts, "python": platform.python_version(),
                "sklearn": sklearn.__version__}
    write_json(BASE / "data/splits/foundation.json", manifest)
    write_json(output / "status.json", {"status": "running"})
    run_audit(frame, parts, config, phase1_config["egnb"]["var_smoothing"], output)
    write_json(output / "status.json", {"status": "complete", "manifest": "phase2/data/splits/foundation.json"})


if __name__ == "__main__":
    main()
