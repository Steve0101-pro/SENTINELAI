from dataclasses import dataclass

import numpy as np
import pandas as pd

from ml.data.ulb import ULB_FEATURE_COLUMNS, ULB_TARGET_COLUMN, validate_ulb_dataset

SCALED_FEATURES = ("Time", "Amount")


@dataclass(frozen=True)
class UlbSplits:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    scaler: dict[str, dict[str, float]]


def prepare_ulb_splits(
    frame: pd.DataFrame,
    train_fraction: float = 0.7,
    validation_fraction: float = 0.15,
) -> UlbSplits:
    """Sort chronologically, split in time order, and scale using training data only."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train_fraction + validation_fraction must be less than 1")

    data = validate_ulb_dataset(frame).sort_values("Time", kind="mergesort").reset_index(drop=True)
    timestamp_group_sizes = data.groupby("Time", sort=True, observed=True).size().to_numpy()
    if len(timestamp_group_sizes) < 3:
        raise ValueError(
            "Dataset must contain at least three distinct timestamps for chronological splits"
        )

    cumulative_group_sizes = np.cumsum(timestamp_group_sizes)
    group_count = len(timestamp_group_sizes)
    desired_train_end = len(data) * train_fraction
    train_boundary = min(
        range(1, group_count - 1),
        key=lambda boundary: (
            abs(cumulative_group_sizes[boundary - 1] - desired_train_end),
            boundary,
        ),
    )

    desired_validation_end = len(data) * (train_fraction + validation_fraction)
    validation_boundary = min(
        range(train_boundary + 1, group_count),
        key=lambda boundary: (
            abs(cumulative_group_sizes[boundary - 1] - desired_validation_end),
            boundary,
        ),
    )
    train_end = int(cumulative_group_sizes[train_boundary - 1])
    validation_end = int(cumulative_group_sizes[validation_boundary - 1])

    partitions = {
        "train": data.iloc[:train_end].copy(),
        "validation": data.iloc[train_end:validation_end].copy(),
        "test": data.iloc[validation_end:].copy(),
    }

    scaler: dict[str, dict[str, float]] = {}
    for column in SCALED_FEATURES:
        mean = float(partitions["train"][column].mean())
        scale = float(partitions["train"][column].std(ddof=0))
        if not np.isfinite(mean):
            raise ValueError(f"Training split has a non-finite mean for {column}")
        if not np.isfinite(scale):
            raise ValueError(f"Training split has a non-finite standard deviation for {column}")
        if scale == 0:
            scale = 1.0
        scaler[column] = {"mean": mean, "scale": scale}
        for partition in partitions.values():
            partition[column] = (partition[column] - mean) / scale

    return UlbSplits(
        train=partitions["train"].loc[:, [*ULB_FEATURE_COLUMNS, ULB_TARGET_COLUMN]],
        validation=partitions["validation"].loc[:, [*ULB_FEATURE_COLUMNS, ULB_TARGET_COLUMN]],
        test=partitions["test"].loc[:, [*ULB_FEATURE_COLUMNS, ULB_TARGET_COLUMN]],
        scaler=scaler,
    )
