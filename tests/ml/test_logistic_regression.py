import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.data.ulb import ULB_COLUMNS
from ml.training.logistic_regression import (
    choose_validation_threshold,
    evaluate_binary_classifier,
    load_ulb_split,
    save_baseline_artifacts,
    train_ulb_logistic_regression,
)


def partition(rows: int, positive_every: int = 5) -> pd.DataFrame:
    labels = np.array([int(index % positive_every == 0) for index in range(rows)])
    data = {
        "Time": np.arange(rows, dtype=np.float64),
        **{
            f"V{index}": np.linspace(-1, 1, rows) + (labels * index)
            for index in range(1, 29)
        },
        "Amount": np.linspace(1, 100, rows),
        "Class": labels,
    }
    return pd.DataFrame(data).loc[:, ULB_COLUMNS]


def test_choose_threshold_from_validation_and_evaluate_confusion_matrix() -> None:
    labels = np.array([0, 0, 1, 1], dtype=np.int8)
    probabilities = np.array([0.1, 0.4, 0.35, 0.9])

    threshold, selected = choose_validation_threshold(labels, probabilities)
    metrics = evaluate_binary_classifier(labels, probabilities, threshold)

    assert 0.35 <= threshold <= 0.9
    assert selected["f1"] == pytest.approx(metrics["f1"])
    assert sum(metrics["confusion_matrix"].values()) == 4
    assert 0 <= metrics["roc_auc"] <= 1
    assert 0 <= metrics["pr_auc_average_precision"] <= 1


def test_train_baseline_weights_only_training_and_uses_validation_threshold() -> None:
    train = partition(100, 8)
    validation = partition(40, 8)
    test = partition(40, 8)

    model, report = train_ulb_logistic_regression(train, validation, test)

    assert model.class_weight == "balanced"
    assert report["training"]["train_rows"] == 100
    assert report["threshold_selection"]["method"] == "maximum F1 on validation set"
    assert report["test"]["evaluation_policy"].endswith("validation only")
    assert report["test"]["selected_threshold"]["confusion_matrix"]["tp"] > 0


def test_baseline_requires_positive_examples_in_training() -> None:
    train = partition(40)
    train["Class"] = 0

    with pytest.raises(ValueError, match="Training split must contain both classes"):
        train_ulb_logistic_regression(train, partition(20), partition(20))


def test_load_ulb_split_rejects_schema_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "train.csv"
    partition(10).drop(columns="V1").to_csv(path, index=False)

    with pytest.raises(ValueError, match="schema mismatch"):
        load_ulb_split(path, "train")


def test_save_baseline_artifacts_records_provenance(tmp_path: Path) -> None:
    train = partition(100, 8)
    model, report = train_ulb_logistic_regression(
        train,
        partition(40, 8),
        partition(40, 8),
    )
    split_manifest = tmp_path / "splits.json"
    split_manifest.write_text(json.dumps({"rows": 180}), encoding="utf-8")
    model_path = tmp_path / "model.joblib"
    report_path = tmp_path / "metrics.json"

    result = save_baseline_artifacts(
        model, report, model_path, report_path, split_manifest
    )

    assert model_path.is_file()
    assert report_path.is_file()
    assert len(result["model_artifact"]["sha256"]) == 64
    assert result["test"]["selected_threshold"]["roc_auc"] >= 0
