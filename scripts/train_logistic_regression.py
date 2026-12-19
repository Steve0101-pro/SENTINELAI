import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.training.logistic_regression import (
    load_ulb_split,
    save_baseline_artifacts,
    train_ulb_logistic_regression,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the ULB Logistic Regression baseline"
    )
    parser.add_argument(
        "--data-dir", type=Path, default=PROJECT_ROOT / "ml/data/processed/ulb"
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        default=PROJECT_ROOT / "artifacts/models/logistic_regression_ulb.joblib",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=PROJECT_ROOT / "artifacts/metrics/logistic_regression_ulb.json",
    )
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    split_manifest = data_dir / "manifest.json"
    if not split_manifest.is_file():
        raise FileNotFoundError(
            f"ULB split manifest is missing: {split_manifest}. "
            "Run scripts/prepare_ulb.py first."
        )

    train = load_ulb_split(data_dir / "train.csv", "train")
    validation = load_ulb_split(data_dir / "validation.csv", "validation")
    test = load_ulb_split(data_dir / "test.csv", "test")
    model, report = train_ulb_logistic_regression(train, validation, test)
    complete_report = save_baseline_artifacts(
        model,
        report,
        args.model_output.resolve(),
        args.report_output.resolve(),
        split_manifest,
    )
    from ml.tracking.mlflow import log_training_run

    run_id = log_training_run(
        model, complete_report, source_manifest=split_manifest
    )
    complete_report["mlflow_run_id"] = run_id
    args.report_output.resolve().write_text(
        json.dumps(complete_report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(complete_report, indent=2))


if __name__ == "__main__":
    main()
