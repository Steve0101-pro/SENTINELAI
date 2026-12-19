import json
import hashlib
import hmac
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import APIRouter, Depends, Header, HTTPException, status
from sqlalchemy.orm import Session

from app.api.schemas.prediction import PredictionRequest, PredictionResponse
from app.db.repositories.prediction import create_prediction_audit
from app.db.session import get_db_session


PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "logistic_regression_ulb.joblib"
METRICS_PATH = PROJECT_ROOT / "artifacts" / "metrics" / "logistic_regression_ulb.json"
MANIFEST_PATH = PROJECT_ROOT / "ml" / "data" / "processed" / "ulb" / "manifest.json"


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


_manifest = _load_json(MANIFEST_PATH)
_metrics = _load_json(METRICS_PATH)
_model_hash = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
if not hmac.compare_digest(_model_hash, _metrics["model_artifact"]["sha256"]):
    raise RuntimeError("ULB model artifact checksum does not match the metrics report")
_manifest_hash = hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest()
if not hmac.compare_digest(
    _manifest_hash, _metrics["source_split_manifest_sha256"]
):
    raise RuntimeError("ULB split manifest checksum does not match the metrics report")

model = joblib.load(MODEL_PATH)
_feature_names = list(_manifest["schema"]["features"])
_scaling = _manifest["scaled_features"]
_threshold = float(_metrics["threshold_selection"]["threshold"])
if len(_feature_names) != int(model.n_features_in_):
    raise RuntimeError(
        "ULB model input width does not match the split manifest feature schema"
    )
if not 0 <= _threshold <= 1:
    raise RuntimeError("ULB model threshold must be between zero and one")
for name in ("Time", "Amount"):
    parameters = _scaling[name]
    if not np.isfinite(float(parameters["mean"])) or not np.isfinite(
        float(parameters["scale"])
    ) or float(parameters["scale"]) <= 0:
        raise RuntimeError(f"Invalid ULB scaling parameters for {name}")

router = APIRouter()


def require_api_key(x_sentinelai_key: str | None = Header(default=None, alias="X-SentinelAI-Key")) -> None:
    configured_key = os.getenv("SENTINELAI_API_KEY")
    if not configured_key or len(configured_key) < 32:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API authentication is not configured with a sufficiently strong key",
        )
    if not x_sentinelai_key:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing API key")
    if not hmac.compare_digest(x_sentinelai_key, configured_key):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid API key")


@router.post("/v1/predict", response_model=PredictionResponse)
def predict(
    request: PredictionRequest,
    _auth: None = Depends(require_api_key),
    db: Session = Depends(get_db_session),
) -> PredictionResponse:
    values = dict(zip(_feature_names, request.feature_values(), strict=True))

    for name in ("Time", "Amount"):
        parameters = _scaling[name]
        mean = float(parameters["mean"])
        scale = float(parameters["scale"])
        if scale == 0:
            raise RuntimeError(f"Invalid zero scale for {name}")
        values[name] = (values[name] - mean) / scale

    features = np.asarray([[values[name] for name in _feature_names]], dtype=np.float64)
    probability = float(model.predict_proba(features)[0, 1])
    prediction = int(probability >= _threshold)

    try:
        create_prediction_audit(
            db,
            model_name=str(_metrics["model"]),
            model_version=_model_hash[:12],
            fraud_probability=probability,
            predicted_label=prediction,
            is_fraud=bool(prediction),
            threshold=_threshold,
        )
    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Prediction audit persistence is unavailable",
        )

    return PredictionResponse(
        prediction=prediction,
        probability=probability,
        is_fraud=bool(prediction),
        threshold=_threshold,
    )


def is_ready() -> bool:
    from app.db.session import database_ready

    key = os.getenv("SENTINELAI_API_KEY")
    return bool(key and len(key) >= 32 and MODEL_PATH.is_file() and database_ready())
