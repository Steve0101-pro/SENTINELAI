from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pendulum
from airflow import DAG
from airflow.exceptions import AirflowException
from airflow.operators.python import PythonOperator

from ml.data.ulb import ULB_TARGET_COLUMN
from ml.tracking.mlflow import enforce_validation_thresholds, register_candidate, require_explicit_approval
from ml.training.logistic_regression import (
    load_ulb_split,
    save_baseline_artifacts,
    train_ulb_logistic_regression,
)

PROJECT_ROOT = Path(os.getenv("SENTINELAI_PROJECT_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = Path(os.getenv("SENTINELAI_ULB_DATA_DIR", PROJECT_ROOT / "ml/data/processed/ulb"))
CANDIDATE_DIR = Path(os.getenv("SENTINELAI_CANDIDATE_DIR", PROJECT_ROOT / "artifacts/candidates"))
MODEL_NAME = os.getenv("SENTINELAI_REGISTERED_MODEL", "sentinelai-ulb-logistic-regression")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train_candidate(**context: object) -> dict[str, str]:
    manifest_path = DATA_DIR / "manifest.json"
    if not manifest_path.is_file():
        raise AirflowException(f"ULB split manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for split_name in ("train", "validation", "test"):
        split_path = DATA_DIR / f"{split_name}.csv"
        expected = manifest.get("splits", {}).get(split_name, {}).get("sha256")
        if not split_path.is_file() or not expected or _sha256(split_path) != expected:
            raise AirflowException(f"ULB {split_name} split is missing or differs from its manifest")
    train = load_ulb_split(DATA_DIR / "train.csv", "train")
    validation = load_ulb_split(DATA_DIR / "validation.csv", "validation")
    test = load_ulb_split(DATA_DIR / "test.csv", "test")
    model, report = train_ulb_logistic_regression(train, validation, test)
    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    model_path = CANDIDATE_DIR / "logistic_regression_ulb.joblib"
    report_path = CANDIDATE_DIR / "logistic_regression_ulb.json"
    save_baseline_artifacts(model, report, model_path, report_path, manifest_path)
    from ml.tracking.mlflow import log_training_run

    run_id = log_training_run(model, report, source_manifest=manifest_path)
    return {"run_id": run_id, "model_path": str(model_path), "report_path": str(report_path)}


def validate_candidate(**context: object) -> dict[str, float]:
    trained = context["ti"].xcom_pull(task_ids="train_candidate")
    report = json.loads(Path(trained["report_path"]).read_text(encoding="utf-8"))
    params = context["params"]
    try:
        minimum_precision = float(params["minimum_validation_precision"])
        minimum_recall = float(params["minimum_validation_recall"])
    except (KeyError, TypeError, ValueError) as error:
        raise AirflowException(
            "Set explicit minimum_validation_precision and minimum_validation_recall when triggering this DAG"
        ) from error
    try:
        return enforce_validation_thresholds(
            report,
            minimum_precision=minimum_precision,
            minimum_recall=minimum_recall,
        )
    except ValueError as error:
        raise AirflowException(str(error)) from error


def register_pending_candidate(**context: object) -> dict[str, str]:
    trained = context["ti"].xcom_pull(task_ids="train_candidate")
    version = register_candidate(trained["run_id"], MODEL_NAME)
    return {"model_name": MODEL_NAME, "version": version}


def human_approval_gate(**context: object) -> None:
    from mlflow import MlflowClient

    registered = context["ti"].xcom_pull(task_ids="register_pending_candidate")
    try:
        require_explicit_approval(
            MlflowClient(), registered["model_name"], registered["version"]
        )
    except PermissionError as error:
        raise AirflowException(str(error)) from error


with DAG(
    dag_id="sentinelai_ulb_candidate_training",
    description="Train and validate the existing ULB Logistic Regression candidate, then require manual MLflow approval.",
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["sentinelai", "training", "approval-gated"],
    params={"minimum_validation_precision": None, "minimum_validation_recall": None},
) as dag:
    train = PythonOperator(task_id="train_candidate", python_callable=train_candidate)
    validate = PythonOperator(task_id="validate_candidate", python_callable=validate_candidate)
    register = PythonOperator(task_id="register_pending_candidate", python_callable=register_pending_candidate)
    approval = PythonOperator(task_id="human_approval_gate", python_callable=human_approval_gate)
    train >> validate >> register >> approval
