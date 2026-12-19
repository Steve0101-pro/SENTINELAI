from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Callable

import numpy as np
import pandas as pd

from ml.features.transactions import FEATURE_COLUMNS

CATEGORICAL_FEATURES = (
    "merchant_category",
    "transaction_channel",
    "location",
)
NUMERIC_FEATURES = tuple(
    feature for feature in FEATURE_COLUMNS if feature not in CATEGORICAL_FEATURES
)
MODEL_METADATA_COLUMNS = (
    "transaction_id",
    "event_timestamp",
    "label_timestamp",
    "is_fraud",
)
MISSING_CATEGORY = "__missing__"


def _numeric_feature(frame: pd.DataFrame, column: str) -> np.ndarray:
    values = pd.to_numeric(frame[column], errors="coerce")
    invalid = frame[column].notna() & values.isna()
    if invalid.any():
        raise ValueError(f"Numeric feature {column} contains non-numeric values")
    result = values.to_numpy(dtype=np.float64)
    if np.isinf(result).any():
        raise ValueError(f"Numeric feature {column} contains infinite values")
    return result


@dataclass(frozen=True)
class ModelPreprocessor:
    numeric_medians: dict[str, float]
    numeric_means: dict[str, float]
    numeric_scales: dict[str, float]
    categorical_values: dict[str, tuple[str, ...]]

    @classmethod
    def fit(cls, frame: pd.DataFrame) -> "ModelPreprocessor":
        _validate_feature_columns(frame)
        medians: dict[str, float] = {}
        means: dict[str, float] = {}
        scales: dict[str, float] = {}

        for column in NUMERIC_FEATURES:
            values = _numeric_feature(frame, column)
            observed = values[~np.isnan(values)]
            median = float(np.median(observed)) if len(observed) else 0.0
            imputed = np.where(np.isnan(values), median, values)
            mean = float(imputed.mean())
            scale = float(imputed.std(ddof=0))
            medians[column] = median
            means[column] = mean
            scales[column] = scale if scale > 0 else 1.0

        categories = {
            column: tuple(
                sorted(
                    {
                        str(value)
                        for value in frame[column]
                        if pd.notna(value)
                    }
                    | {MISSING_CATEGORY}
                )
            )
            for column in CATEGORICAL_FEATURES
        }
        return cls(
            numeric_medians=medians,
            numeric_means=means,
            numeric_scales=scales,
            categorical_values=categories,
        )

    @property
    def feature_names(self) -> tuple[str, ...]:
        numeric_names = tuple(
            [
                *NUMERIC_FEATURES,
                *(f"{name}__missing" for name in NUMERIC_FEATURES),
            ]
        )
        categorical_names = tuple(
            f"{column}={value}"
            for column in CATEGORICAL_FEATURES
            for value in self.categorical_values[column]
        )
        return (*numeric_names, *categorical_names)

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        _validate_feature_columns(frame)
        numeric_values: list[np.ndarray] = []
        missing_indicators: list[np.ndarray] = []

        for column in NUMERIC_FEATURES:
            values = _numeric_feature(frame, column)
            missing = np.isnan(values)
            imputed = np.where(missing, self.numeric_medians[column], values)
            scaled = (
                imputed - self.numeric_means[column]
            ) / self.numeric_scales[column]
            numeric_values.append(scaled)
            missing_indicators.append(missing.astype(np.float64))

        encoded_categories: list[np.ndarray] = []
        for column in CATEGORICAL_FEATURES:
            values = frame[column].map(
                lambda value: MISSING_CATEGORY if pd.isna(value) else str(value)
            )
            known_values = self.categorical_values[column]
            for category in known_values:
                encoded_categories.append(
                    values.eq(category).to_numpy(dtype=np.float64)
                )

        matrix = np.column_stack(
            [*numeric_values, *missing_indicators, *encoded_categories]
        )
        if not np.isfinite(matrix).all():
            raise ValueError("Transformed model features contain non-finite values")
        return matrix

    def to_dict(self) -> dict[str, object]:
        return {
            "numeric_medians": self.numeric_medians,
            "numeric_means": self.numeric_means,
            "numeric_scales": self.numeric_scales,
            "categorical_values": {
                column: list(values)
                for column, values in self.categorical_values.items()
            },
            "feature_names": list(self.feature_names),
        }

    @classmethod
    def from_dict(cls, state: dict[str, object]) -> "ModelPreprocessor":
        try:
            preprocessor = cls(
                numeric_medians={
                    key: float(value)
                    for key, value in dict(state["numeric_medians"]).items()
                },
                numeric_means={
                    key: float(value)
                    for key, value in dict(state["numeric_means"]).items()
                },
                numeric_scales={
                    key: float(value)
                    for key, value in dict(state["numeric_scales"]).items()
                },
                categorical_values={
                    key: tuple(str(value) for value in values)
                    for key, values in dict(state["categorical_values"]).items()
                },
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid serialized model preprocessor") from error

        if (
            set(preprocessor.numeric_medians) != set(NUMERIC_FEATURES)
            or set(preprocessor.numeric_means) != set(NUMERIC_FEATURES)
            or set(preprocessor.numeric_scales) != set(NUMERIC_FEATURES)
            or set(preprocessor.categorical_values) != set(CATEGORICAL_FEATURES)
        ):
            raise ValueError("Serialized model preprocessor feature schema is incompatible")
        if any(
            not np.isfinite(value)
            for mapping in (
                preprocessor.numeric_medians,
                preprocessor.numeric_means,
                preprocessor.numeric_scales,
            )
            for value in mapping.values()
        ) or any(value <= 0 for value in preprocessor.numeric_scales.values()):
            raise ValueError("Serialized model preprocessor contains invalid statistics")
        if any(
            not values
            or MISSING_CATEGORY not in values
            or len(set(values)) != len(values)
            for values in preprocessor.categorical_values.values()
        ):
            raise ValueError("Serialized model preprocessor contains invalid categories")
        if "feature_names" in state and list(state["feature_names"]) != list(
            preprocessor.feature_names
        ):
            raise ValueError("Serialized model preprocessor feature order is inconsistent")
        return preprocessor


@dataclass(frozen=True)
class PreparedModelData:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    preprocessor: ModelPreprocessor
    feature_names: tuple[str, ...]


def _validate_feature_columns(frame: pd.DataFrame) -> None:
    missing = sorted(set(FEATURE_COLUMNS).difference(frame.columns))
    if missing:
        raise ValueError(f"Model feature data is missing columns: {missing}")


def chronological_splits(
    frame: pd.DataFrame,
    train_fraction: float = 0.7,
    validation_fraction: float = 0.15,
) -> dict[str, pd.DataFrame]:
    """Split by event time, keeping transactions sharing a timestamp together."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train_fraction + validation_fraction must be less than 1")
    if frame.empty:
        raise ValueError("Historical feature dataset is empty")
    if "event_timestamp" not in frame:
        raise ValueError("Historical feature dataset is missing event_timestamp")

    data = frame.copy()
    data["event_timestamp"] = pd.to_datetime(
        data["event_timestamp"], utc=True, errors="coerce"
    )
    if data["event_timestamp"].isna().any():
        raise ValueError("Historical event timestamps must be valid and non-missing")
    data = data.sort_values("event_timestamp", kind="mergesort").reset_index(drop=True)

    group_sizes = data.groupby("event_timestamp", sort=True, observed=True).size().to_numpy()
    if len(group_sizes) < 3:
        raise ValueError("At least three distinct timestamps are required for data splits")

    cumulative = np.cumsum(group_sizes)
    desired_train_end = len(data) * train_fraction
    train_boundary = min(
        range(1, len(group_sizes) - 1),
        key=lambda boundary: (
            abs(cumulative[boundary - 1] - desired_train_end),
            boundary,
        ),
    )
    desired_validation_end = len(data) * (train_fraction + validation_fraction)
    validation_boundary = min(
        range(train_boundary + 1, len(group_sizes)),
        key=lambda boundary: (
            abs(cumulative[boundary - 1] - desired_validation_end),
            boundary,
        ),
    )
    train_end = int(cumulative[train_boundary - 1])
    validation_end = int(cumulative[validation_boundary - 1])

    splits = {
        "train": data.iloc[:train_end].copy(),
        "validation": data.iloc[train_end:validation_end].copy(),
        "test": data.iloc[validation_end:].copy(),
    }
    if any(split.empty for split in splits.values()):
        raise ValueError("Chronological split produced an empty partition")
    return splits


def prepare_model_data(
    historical_features: pd.DataFrame,
    train_fraction: float = 0.7,
    validation_fraction: float = 0.15,
) -> PreparedModelData:
    required = {*FEATURE_COLUMNS, *MODEL_METADATA_COLUMNS}
    missing = sorted(required.difference(historical_features.columns))
    if missing:
        raise ValueError(f"Historical feature data is missing columns: {missing}")
    if historical_features["transaction_id"].isna().any():
        raise ValueError("Transaction IDs must not be missing")
    if historical_features["transaction_id"].duplicated().any():
        raise ValueError("Transaction IDs must be unique")
    labels = historical_features["is_fraud"]
    if labels.isna().any() or not labels.isin([True, False, 0, 1]).all():
        raise ValueError("Fraud labels must be binary and non-missing")

    splits = chronological_splits(
        historical_features,
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
    )
    preprocessor = ModelPreprocessor.fit(splits["train"].loc[:, FEATURE_COLUMNS])

    prepared: dict[str, pd.DataFrame] = {}
    for name, partition in splits.items():
        matrix = preprocessor.transform(partition.loc[:, FEATURE_COLUMNS])
        prepared[name] = pd.DataFrame(
            {
                "transaction_id": partition["transaction_id"].to_numpy(),
                "event_timestamp": partition["event_timestamp"].to_numpy(),
                "label_timestamp": partition["label_timestamp"].to_numpy(),
                "is_fraud": partition["is_fraud"].astype("int8").to_numpy(),
                "features": list(matrix),
            }
        )

    return PreparedModelData(
        train=prepared["train"],
        validation=prepared["validation"],
        test=prepared["test"],
        preprocessor=preprocessor,
        feature_names=preprocessor.feature_names,
    )


def transform_online_features(
    preprocessor: ModelPreprocessor,
    online_features: pd.DataFrame,
) -> np.ndarray:
    return preprocessor.transform(online_features)


def write_model_data(
    prepared: PreparedModelData,
    output_dir: str | Path,
    historical_features: pd.DataFrame,
) -> None:
    import hashlib
    import json
    import os
    import tempfile
    from datetime import datetime, timezone

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    def atomic_write(path: Path, writer: Callable[[BinaryIO], None]) -> None:
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=output,
                prefix=f".{path.name}.",
                suffix=".tmp",
                mode="w+b",
                delete=False,
            ) as handle:
                temporary = Path(handle.name)
                writer(handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    split_files: dict[str, dict[str, object]] = {}
    for name in ("train", "validation", "test"):
        partition = getattr(prepared, name)
        matrix = np.stack(partition["features"].to_numpy())
        labels = partition["is_fraud"].to_numpy(dtype=np.int8)
        path = output / f"{name}.npz"
        transaction_ids = partition["transaction_id"].astype(str).to_numpy()
        event_timestamps = partition["event_timestamp"].astype(str).to_numpy()
        atomic_write(
            path,
            lambda handle, x=matrix, y=labels, ids=transaction_ids, times=event_timestamps: np.savez_compressed(
                handle, X=x, y=y, transaction_id=ids, event_timestamp=times
            ),
        )
        split_files[name] = {
            "path": path.name,
            "rows": int(len(labels)),
            "fraud_count": int(labels.sum()),
            "class_counts": {
                str(label): int(count)
                for label, count in pd.Series(labels).value_counts().sort_index().items()
            },
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    preprocessor_path = output / "preprocessor.json"
    preprocessor_json = json.dumps(prepared.preprocessor.to_dict(), indent=2) + "\n"
    atomic_write(
        preprocessor_path,
        lambda handle: handle.write(preprocessor_json.encode("utf-8")),
    )
    historical_path = output / "historical_features.parquet"
    temporary_historical: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output,
            prefix=f".{historical_path.stem}.",
            suffix=".parquet",
            delete=False,
        ) as handle:
            temporary_historical = Path(handle.name)
        historical_features.to_parquet(temporary_historical, index=False)
        os.replace(temporary_historical, historical_path)
    finally:
        if temporary_historical is not None:
            temporary_historical.unlink(missing_ok=True)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "rows": len(historical_features),
        "fraud_count": int(historical_features["is_fraud"].sum()),
        "class_counts": {
            str(label): int(count)
            for label, count in historical_features["is_fraud"]
            .astype(int)
            .value_counts()
            .sort_index()
            .items()
        },
        "binary_classification_ready": bool(
            historical_features["is_fraud"].nunique() == 2
        ),
        "feature_columns": list(FEATURE_COLUMNS),
        "model_feature_names": list(prepared.feature_names),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "numeric_features": list(NUMERIC_FEATURES),
        "split_method": "chronological; equal event timestamps remain together",
        "splits": split_files,
        "preprocessor": {
            "path": preprocessor_path.name,
            "sha256": hashlib.sha256(preprocessor_path.read_bytes()).hexdigest(),
        },
        "historical_features": {
            "path": historical_path.name,
            "sha256": hashlib.sha256(historical_path.read_bytes()).hexdigest(),
        },
    }
    manifest_path = output / "manifest.json"
    atomic_write(
        manifest_path,
        lambda handle: handle.write(
            (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
        ),
    )
