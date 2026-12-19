from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from ml.data.ulb import ULB_FEATURE_COLUMNS, ULB_TARGET_COLUMN
from ml.training.logistic_regression import (
    choose_validation_threshold,
    evaluate_binary_classifier,
    load_ulb_split,
    save_baseline_artifacts,
)


def _validate_binary_partition(frame: pd.DataFrame, name: str) -> None:
    labels = frame[ULB_TARGET_COLUMN].to_numpy(dtype=np.int8)
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError(
            f"{name} split must contain both classes; "
            f"observed class counts={frame[ULB_TARGET_COLUMN].value_counts().to_dict()}"
        )


def train_ulb_random_forest(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[RandomForestClassifier, dict[str, Any]]:
    """Fit the ULB random forest baseline and evaluate it at a validation threshold."""
    expected = [*ULB_FEATURE_COLUMNS, ULB_TARGET_COLUMN]
    for frame, name in ((train, "train"), (validation, "validation"), (test, "test")):
        if frame.columns.tolist() != expected:
            raise ValueError(f"{name} split columns do not match the ULB schema")
        if frame.empty:
            raise ValueError(f"{name} split is empty")
        values = frame.loc[:, expected].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"{name} split contains missing or non-finite values")
        if not frame[ULB_TARGET_COLUMN].isin([0, 1]).all():
            raise ValueError(f"{name} split labels must be binary")

    _validate_binary_partition(train, "Training")
    _validate_binary_partition(validation, "Validation")
    _validate_binary_partition(test, "Test")

    train_features = train.loc[:, ULB_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    train_labels = train[ULB_TARGET_COLUMN].to_numpy(dtype=np.int8)
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(train_features, train_labels)

    validation_labels = validation[ULB_TARGET_COLUMN].to_numpy(dtype=np.int8)
    validation_probabilities = model.predict_proba(
        validation.loc[:, ULB_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    )[:, 1]
    threshold, selected_validation = choose_validation_threshold(
        validation_labels, validation_probabilities
    )

    test_labels = test[ULB_TARGET_COLUMN].to_numpy(dtype=np.int8)
    test_probabilities = model.predict_proba(
        test.loc[:, ULB_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    )[:, 1]

    report: dict[str, Any] = {
        "model": "RandomForestClassifier",
        "training": {
            "n_estimators": 100,
            "max_depth": 12,
            "class_weight": "balanced_subsample",
            "random_state": 42,
            "n_jobs": -1,
            "train_rows": len(train),
            "train_class_counts": {
                str(label): int(count)
                for label, count in train[ULB_TARGET_COLUMN].value_counts().sort_index().items()
            },
        },
        "threshold_selection": {
            "method": "maximum F1 on validation set",
            "validation_metrics_at_selected_threshold": selected_validation,
            "threshold": threshold,
        },
        "validation": {
            "default_threshold_0_5": evaluate_binary_classifier(
                validation_labels, validation_probabilities, 0.5
            ),
            "selected_threshold": evaluate_binary_classifier(
                validation_labels, validation_probabilities, threshold
            ),
        },
        "test": {
            "evaluation_policy": "final holdout; threshold selected on validation only",
            "selected_threshold": evaluate_binary_classifier(
                test_labels, test_probabilities, threshold
            ),
        },
    }
    return model, report


# Descriptive alias for callers that use the baseline suffix.
train_ulb_random_forest_baseline = train_ulb_random_forest


__all__ = [
    "choose_validation_threshold",
    "evaluate_binary_classifier",
    "load_ulb_split",
    "save_baseline_artifacts",
    "train_ulb_random_forest",
    "train_ulb_random_forest_baseline",
]
