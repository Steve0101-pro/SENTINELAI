from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from typing import Any


def _mlflow() -> Any:
    try:
        import mlflow
    except ImportError as error:
        raise RuntimeError("Install the pinned mlflow dependency to track candidate runs") from error
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns"))
    return mlflow


def _manifest_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_candidate_report(report: dict[str, Any]) -> dict[str, float]:
    """Validate report shape and return selected validation metrics for gates."""
    try:
        selected = report["validation"]["selected_threshold"]
        metrics = {
            name: float(selected[name]) for name in ("precision", "recall", "f1", "pr_auc_average_precision")
        }
        threshold = float(report["threshold_selection"]["threshold"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Training report is missing required validation metrics") from error
    if not all(math.isfinite(value) for value in (*metrics.values(), threshold)):
        raise ValueError("Candidate validation metrics and threshold must be finite")
    if not 0 <= threshold <= 1:
        raise ValueError("Candidate threshold must be between zero and one")
    if any(not 0 <= value <= 1 for value in metrics.values()):
        raise ValueError("Candidate validation metrics must be between zero and one")
    if not report.get("model") or not report.get("training", {}).get("train_rows"):
        raise ValueError("Training report must identify the model and training rows")
    return metrics


def enforce_validation_thresholds(
    report: dict[str, Any], *, minimum_precision: float, minimum_recall: float
) -> dict[str, float]:
    metrics = validate_candidate_report(report)
    for name, threshold in (("precision", minimum_precision), ("recall", minimum_recall)):
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError(f"Minimum validation {name} must be finite and between zero and one")
        if metrics[name] < threshold:
            raise ValueError(
                f"Candidate validation {name}={metrics[name]:.6f} is below required {threshold:.6f}"
            )
    return metrics


def log_training_run(
    model: Any,
    report: dict[str, Any],
    *,
    source_manifest: str | Path,
    experiment_name: str = "sentinelai-ulb-candidates",
) -> str:
    mlflow = _mlflow()
    metrics = validate_candidate_report(report)
    source_hash = _manifest_sha256(source_manifest)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run() as run:
        mlflow.set_tag("sentinelai.model_name", str(report["model"]))
        mlflow.set_tag("sentinelai.source_manifest_sha256", source_hash)
        mlflow.set_tag("sentinelai.approval_status", "not_registered")
        mlflow.log_param("train_rows", int(report["training"]["train_rows"]))
        mlflow.log_param("threshold", float(report["threshold_selection"]["threshold"]))
        mlflow.log_metrics({f"validation_{name}": value for name, value in metrics.items()})
        test_metrics = report.get("test", {}).get("selected_threshold", {})
        for name in ("precision", "recall", "f1", "pr_auc_average_precision", "roc_auc"):
            if name in test_metrics and math.isfinite(float(test_metrics[name])):
                mlflow.log_metric(f"test_{name}", float(test_metrics[name]))
        mlflow.log_dict(report, "training_report.json")
        mlflow.sklearn.log_model(sk_model=model, name="model")
        return str(run.info.run_id)


def register_candidate(run_id: str, registered_model_name: str) -> str:
    """Register a candidate in Pending status; this function never approves it."""
    if not run_id.strip() or not registered_model_name.strip():
        raise ValueError("An MLflow run ID and registered model name are required")
    mlflow = _mlflow()
    from mlflow import MlflowClient

    model_uri = f"runs:/{run_id}/model"
    version = mlflow.register_model(model_uri=model_uri, name=registered_model_name)
    client = MlflowClient()
    client.set_model_version_tag(
        registered_model_name, str(version.version), "sentinelai.approval_status", "pending"
    )
    client.set_model_version_tag(
        registered_model_name, str(version.version), "sentinelai.source_run_id", run_id
    )
    return str(version.version)


def require_explicit_approval(client: Any, model_name: str, version: str) -> None:
    """Require a reviewer-maintained MLflow approval tag, approver, and timestamp."""
    model_version = client.get_model_version(model_name, version)
    tags = model_version.tags or {}
    if tags.get("sentinelai.approval_status") != "approved":
        raise PermissionError("Model version is pending human approval; no promotion is allowed")
    if not tags.get("sentinelai.approved_by") or not tags.get("sentinelai.approved_at"):
        raise PermissionError("Approval requires sentinelai.approved_by and sentinelai.approved_at tags")
