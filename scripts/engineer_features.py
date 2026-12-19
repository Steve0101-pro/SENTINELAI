import argparse
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.features.transactions import engineer_transaction_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Engineer leakage-safe transaction features for Feast"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "ml/data/raw/synthetic_transactions.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT
        / "feature_store/feature_repo/data/engineered_transactions.parquet",
    )
    args = parser.parse_args()

    source = args.input.resolve()
    output = args.output.resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Transaction input file does not exist: {source}")
    if output.exists() and not output.is_file():
        raise IsADirectoryError(f"Feature output path is not a file: {output}")

    features = engineer_transaction_features(pd.read_csv(source))
    output.parent.mkdir(parents=True, exist_ok=True)

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output.parent,
            prefix=f".{output.stem}.",
            suffix=".parquet",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
        features.to_parquet(temporary_path, index=False)
        os.replace(temporary_path, output)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    print(f"Engineered {len(features)} transactions to {output}")


if __name__ == "__main__":
    main()
