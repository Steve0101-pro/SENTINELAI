import csv
from pathlib import Path

import numpy as np
import pandas as pd

ULB_FEATURE_COLUMNS = ["Time", *[f"V{index}" for index in range(1, 29)], "Amount"]
ULB_TARGET_COLUMN = "Class"
ULB_COLUMNS = [*ULB_FEATURE_COLUMNS, ULB_TARGET_COLUMN]


def validate_ulb_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize the ULB credit-card dataset columns and values."""
    if frame.empty:
        raise ValueError("ULB dataset is empty")
    if not frame.columns.is_unique:
        duplicate_columns = frame.columns[frame.columns.duplicated()].tolist()
        raise ValueError(f"ULB dataset contains duplicate columns: {duplicate_columns}")

    missing_columns = [column for column in ULB_COLUMNS if column not in frame.columns]
    extra_columns = [column for column in frame.columns if column not in ULB_COLUMNS]
    if missing_columns or extra_columns:
        raise ValueError(
            f"ULB dataset columns mismatch; missing={missing_columns}, extra={extra_columns}"
        )

    validated = frame.loc[:, ULB_COLUMNS].copy()
    invalid_numeric: dict[str, list[int]] = {}
    for column in ULB_COLUMNS:
        numeric = pd.to_numeric(validated[column], errors="coerce")
        invalid_mask = numeric.isna() | ~np.isfinite(numeric.to_numpy(dtype=np.float64))
        if invalid_mask.any():
            invalid_numeric[column] = validated.index[invalid_mask].tolist()[:10]
        validated[column] = numeric

    if invalid_numeric:
        raise ValueError(
            "ULB dataset contains missing, non-numeric, or non-finite numeric values; "
            f"first invalid row indexes by column: {invalid_numeric}"
        )
    if (validated["Time"] < 0).any():
        raise ValueError("ULB Time values must be non-negative")
    if not np.equal(validated["Time"], np.floor(validated["Time"])).all():
        raise ValueError("ULB Time values must be integer seconds")
    if (validated["Amount"] < 0).any():
        raise ValueError("ULB Amount values must be non-negative")
    if not validated[ULB_TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError("ULB Class values must be binary (0 or 1)")

    validated["Time"] = validated["Time"].astype("int64")
    validated[ULB_TARGET_COLUMN] = validated[ULB_TARGET_COLUMN].astype("int8")
    return validated


def load_ulb_dataset(path: str | Path) -> pd.DataFrame:
    """Load a ULB CSV, reject ambiguous headers, and validate its values."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"ULB dataset file does not exist or is not a file: {source}")

    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle), None)
    if not header:
        raise ValueError(f"ULB dataset file is empty: {source}")
    if len(header) != len(set(header)):
        duplicates = sorted({column for column in header if header.count(column) > 1})
        raise ValueError(f"ULB dataset contains duplicate CSV columns: {duplicates}")

    frame = pd.read_csv(source, on_bad_lines="error", low_memory=False)
    return validate_ulb_dataset(frame)
