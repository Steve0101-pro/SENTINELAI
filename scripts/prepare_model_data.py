import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.features.store import load_feature_store, retrieve_historical_features
from ml.training.data import prepare_model_data, write_model_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Retrieve point-in-time Feast features and prepare model datasets"
    )
    parser.add_argument(
        "--repo-path",
        type=Path,
        default=PROJECT_ROOT / "feature_store/feature_repo",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT
        / "feature_store/feature_repo/data/engineered_transactions.parquet",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "ml/data/processed/synthetic_model_data",
    )
    args = parser.parse_args()

    store = load_feature_store(args.repo_path)
    historical = retrieve_historical_features(store, args.input)
    prepared = prepare_model_data(historical)
    write_model_data(prepared, args.output_dir, historical)
    class_counts = historical["is_fraud"].astype(int).value_counts().to_dict()
    print(
        f"Prepared {len(historical)} historical examples; "
        f"class counts={class_counts}; output={args.output_dir.resolve()}"
    )
    if historical["is_fraud"].nunique() < 2:
        print(
            "WARNING: this dataset does not contain both fraud classes; "
            "it is not ready for binary classifier fitting."
        )


if __name__ == "__main__":
    main()
