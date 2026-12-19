from __future__ import annotations

import hashlib
import json
import os
import tempfile
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TextIO

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ml.data.ulb import ULB_FEATURE_COLUMNS, ULB_TARGET_COLUMN


def load_ulb_split(path: str | Path, split_name: str) -> pd.DataFrame:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"{split_name} split does not exist: {source}")
    frame = pd.read_csv(source)
    expected_columns = [*ULB_FEATURE_COLUMNS, ULB_TARGET_COLUMN]
    if frame.columns.tolist() != expected_columns:
        raise ValueError(
            f"{split_name} split schema mismatch; expected {expected_columns}, "
            f"received {frame.columns.tolist()}"
        )
    if frame.empty:
        raise ValueError(f"{split_name} split is empty")
    values = frame.loc[:, expected_columns].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"{split_name} split contains missing or non-finite values")
    if not frame[ULB_TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError(f"{split_name} split labels must be binary")
    frame[ULB_TARGET_COLUMN] = frame[ULB_TARGET_COLUMN].astype("int8")
    return frame


def _validate_binary_partition(frame: pd.DataFrame, name: str) -> None:
    labels = frame[ULB_TARGET_COLUMN].to_numpy(dtype=np.int8)
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError(
            f"{name} split must contain both classes; "
            f"observed class counts={frame[ULB_TARGET_COLUMN].value_counts().to_dict()}"
        )


def choose_validation_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[float, dict[str, float]]:
    """Choose the F1-maximizing threshold using validation labels only."""
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Validation labels must contain both classes for threshold selection")
    if len(labels) != len(probabilities) or not np.isfinite(probabilities).all():
        raise ValueError("Validation probabilities must be finite and match label count")

    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    if not len(thresholds):
        raise ValueError("Validation probabilities did not produce any thresholds")
    f1_values = (
        2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-15)
    )
    best_index = int(np.argmax(f1_values))
    threshold = float(thresholds[best_index])
    return threshold, {
        "precision": float(precision[best_index]),
        "recall": float(recall[best_index]),
        "f1": float(f1_values[best_index]),
    }


def evaluate_binary_classifier(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Evaluation labels must contain both classes")
    if len(labels) != len(probabilities) or not np.isfinite(probabilities).all():
        raise ValueError("Evaluation probabilities must be finite and match label count")
    if not 0 <= threshold <= 1:
        raise ValueError("Classification threshold must be between zero and one")

    predictions = (probabilities >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "pr_auc_average_precision": float(average_precision_score(labels, probabilities)),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def train_ulb_logistic_regression(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[LogisticRegression, dict[str, Any]]:
    """Fit class-weighted logistic regression and evaluate at a validation threshold."""
    for frame, name in ((train, "train"), (validation, "validation"), (test, "test")):
        expected = [*ULB_FEATURE_COLUMNS, ULB_TARGET_COLUMN]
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
    model = LogisticRegression(
        class_weight="balanced",
        solver="lbfgs",
        max_iter=1000,
        random_state=42,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=ConvergenceWarning)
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
        "model": "LogisticRegression",
        "training": {
            "class_weight": "balanced",
            "solver": "lbfgs",
            "max_iter": 1000,
            "random_state": 42,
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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write(path: Path, writer: Callable[[TextIO], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def save_baseline_artifacts(
    model: LogisticRegression,
    report: dict[str, Any],
    model_path: str | Path,
    report_path: str | Path,
    split_manifest_path: str | Path,
) -> dict[str, Any]:
    import joblib

    model_output = Path(model_path)
    report_output = Path(report_path)
    manifest_path = Path(split_manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"ULB split manifest does not exist: {manifest_path}")

    model_output.parent.mkdir(parents=True, exist_ok=True)
    temporary_model: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=model_output.parent,
            prefix=f".{model_output.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_model = Path(handle.name)
        joblib.dump(model, temporary_model)
        os.replace(temporary_model, model_output)
    finally:
        if temporary_model is not None:
            temporary_model.unlink(missing_ok=True)

    complete_report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_split_manifest": str(manifest_path.resolve()),
        "source_split_manifest_sha256": _sha256_file(manifest_path),
        "model_artifact": {
            "path": str(model_output.resolve()),
            "sha256": _sha256_file(model_output),
        },
        **report,
    }
    _atomic_write(
        report_output,
        lambda handle: handle.write(json.dumps(complete_report, indent=2) + "\n"),
    )
    return complete_report
