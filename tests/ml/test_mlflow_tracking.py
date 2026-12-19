from __future__ import annotations

import pytest

from ml.tracking.mlflow import enforce_validation_thresholds, require_explicit_approval, validate_candidate_report


def valid_report():
    return {
        "model": "LogisticRegression",
        "training": {"train_rows": 20},
        "threshold_selection": {"threshold": 0.75},
        "validation": {
            "selected_threshold": {
                "precision": 0.8,
                "recall": 0.7,
                "f1": 0.75,
                "pr_auc_average_precision": 0.84,
            }
        },
    }


def test_candidate_report_validation_uses_validation_metrics_only() -> None:
    metrics = validate_candidate_report(valid_report())
    assert metrics["f1"] == pytest.approx(0.75)


def test_candidate_report_rejects_nonfinite_or_malformed_metrics() -> None:
    report = valid_report()
    report["validation"]["selected_threshold"]["recall"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        validate_candidate_report(report)


class FakeVersion:
    def __init__(self, tags):
        self.tags = tags


class FakeClient:
    def __init__(self, tags):
        self.tags = tags

    def get_model_version(self, model_name: str, version: str) -> FakeVersion:
        return FakeVersion(self.tags)


def test_pending_model_is_never_approved_implicitly() -> None:
    client = FakeClient({"sentinelai.approval_status": "pending"})
    with pytest.raises(PermissionError, match="human approval"):
        require_explicit_approval(client, "candidate", "1")


def test_approval_requires_status_reviewer_and_time() -> None:
    client = FakeClient({"sentinelai.approval_status": "approved"})
    with pytest.raises(PermissionError, match="approved_by"):
        require_explicit_approval(client, "candidate", "1")
    client = FakeClient({
        "sentinelai.approval_status": "approved",
        "sentinelai.approved_by": "reviewer@example.test",
        "sentinelai.approved_at": "2026-01-01T00:00:00Z",
    })
    require_explicit_approval(client, "candidate", "1")


def test_validation_gate_requires_explicit_thresholds_to_be_met() -> None:
    with pytest.raises(ValueError, match="below required"):
        enforce_validation_thresholds(
            valid_report(), minimum_precision=0.85, minimum_recall=0.65
        )
    result = enforce_validation_thresholds(
        valid_report(), minimum_precision=0.8, minimum_recall=0.7
    )
    assert result["precision"] == pytest.approx(0.8)
