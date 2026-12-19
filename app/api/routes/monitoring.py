from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Response
from fastapi.responses import HTMLResponse
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Gauge, generate_latest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.routes.prediction import is_ready
from app.db.models.prediction import PredictionAudit, ProcessedTransactionEvent
from app.db.session import get_db_session

router = APIRouter()
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DRIFT_REPORT = Path(
    os.getenv(
        "DRIFT_REPORT_PATH",
        PROJECT_ROOT / "artifacts" / "monitoring" / "drift" / "latest.json",
    )
)
WATCH_FRAUD_RATE = 0.10


def _drift_summary() -> dict[str, Any]:
    if not DRIFT_REPORT.is_file():
        return {"available": False, "status": "not_run"}
    try:
        report = json.loads(DRIFT_REPORT.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"available": False, "status": "unreadable"}
    return {
        "available": True,
        "status": "report_available_review_required",
        "generated_at_utc": report.get("generated_at_utc"),
        "reference_rows": report.get("reference_rows"),
        "current_rows": report.get("current_rows"),
    }


def build_monitoring_summary(session: Session) -> dict[str, Any]:
    total_predictions = int(session.scalar(select(func.count()).select_from(PredictionAudit)) or 0)
    predicted_fraud = int(
        session.scalar(
            select(func.count()).select_from(PredictionAudit).where(PredictionAudit.predicted_label == 1)
        )
        or 0
    )
    cutoff = datetime.now(timezone.utc) - timedelta(minutes=15)
    recent_total = int(
        session.scalar(
            select(func.count()).select_from(PredictionAudit).where(PredictionAudit.predicted_at >= cutoff)
        )
        or 0
    )
    recent_fraud = int(
        session.scalar(
            select(func.count())
            .select_from(PredictionAudit)
            .where(PredictionAudit.predicted_at >= cutoff, PredictionAudit.predicted_label == 1)
        )
        or 0
    )
    event_total = int(
        session.scalar(select(func.count()).select_from(ProcessedTransactionEvent)) or 0
    )
    average_probability = session.scalar(select(func.avg(PredictionAudit.fraud_probability)))
    recent_rate = recent_fraud / recent_total if recent_total else 0.0
    model_health = "ready" if is_ready() else "unavailable"
    alerts: list[dict[str, str]] = []
    if model_health != "ready":
        alerts.append({"severity": "critical", "code": "model_or_api_not_ready", "message": "API key, model artifact, or database readiness check failed."})
    if recent_total and recent_rate > WATCH_FRAUD_RATE:
        alerts.append(
            {
                "severity": "warning",
                "code": "elevated_predicted_fraud_rate",
                "message": "15-minute predicted fraud rate exceeded the starter 10% watch threshold.",
            }
        )
    drift = _drift_summary()
    if not drift["available"]:
        alerts.append(
            {
                "severity": "info",
                "code": "drift_report_missing",
                "message": "No Evidently drift report is available; drift status is unknown.",
            }
        )
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_health": model_health,
        "prediction_audits": {
            "total": total_predictions,
            "predicted_fraud": predicted_fraud,
            "average_probability": float(average_probability) if average_probability is not None else None,
            "last_15m_total": recent_total,
            "last_15m_fraud_rate": recent_rate,
        },
        "stream": {"persisted_unique_events": event_total},
        "drift": drift,
        "alerts": alerts,
        "alert_policy": {
            "fraud_rate_watch_threshold": WATCH_FRAUD_RATE,
            "note": "Starter local monitoring threshold; it is not a validated production policy.",
        },
    }


@router.get("/monitoring/summary")
def monitoring_summary(session: Session = Depends(get_db_session)) -> dict[str, Any]:
    return build_monitoring_summary(session)


@router.get("/monitoring/drift")
def drift_status() -> dict[str, Any]:
    return _drift_summary()


@router.get("/metrics")
def prometheus_metrics(session: Session = Depends(get_db_session)) -> Response:
    summary = build_monitoring_summary(session)
    registry = CollectorRegistry()
    predictions = summary["prediction_audits"]
    Gauge("sentinelai_predictions_total", "Persisted prediction audit rows", registry=registry).set(predictions["total"])
    Gauge("sentinelai_predicted_fraud_total", "Persisted predicted fraud labels", registry=registry).set(predictions["predicted_fraud"])
    Gauge("sentinelai_prediction_fraud_rate_15m", "Predicted fraud proportion in the last 15 minutes", registry=registry).set(predictions["last_15m_fraud_rate"])
    Gauge("sentinelai_stream_events_total", "Unique Kafka transaction events persisted", registry=registry).set(summary["stream"]["persisted_unique_events"])
    Gauge("sentinelai_drift_report_available", "Whether a drift report was produced (not whether drift passed)", registry=registry).set(1 if summary["drift"]["available"] else 0)
    return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)


@router.get("/dashboard", response_class=HTMLResponse)
def dashboard() -> str:
    return """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SentinelAI local monitoring</title><style>
body{font:16px system-ui;background:#101827;color:#e5edf7;margin:0;padding:2rem}main{max-width:980px;margin:auto}h1{color:#7dd3fc}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:1rem}.card{background:#1d2b3d;padding:1.2rem;border-radius:10px}.value{font-size:1.5rem;font-weight:700}li{margin:.5rem 0}.muted{color:#9eb0c7}
</style></head><body><main><h1>SentinelAI monitoring</h1><p class="muted">Local development dashboard. Aggregate counts only; no raw transaction data is displayed.</p>
<div class="grid"><section class="card"><h2>Model health</h2><div class="value" id="model">Loading</div></section><section class="card"><h2>Audited predictions</h2><div class="value" id="predictions">Loading</div></section><section class="card"><h2>Predicted fraud rate (15m)</h2><div class="value" id="rate">Loading</div></section><section class="card"><h2>Persisted stream events</h2><div class="value" id="events">Loading</div></section><section class="card"><h2>Feature drift</h2><div class="value" id="drift">Loading</div></section></div>
<section class="card"><h2>Alerts / review items</h2><ul id="alerts"><li>Loading</li></ul></section><p id="updated" class="muted"></p></main>
<script>
async function refresh(){try{const r=await fetch('/monitoring/summary',{cache:'no-store'});if(!r.ok)throw new Error('HTTP '+r.status);const d=await r.json();document.getElementById('model').textContent=d.model_health;document.getElementById('predictions').textContent=d.prediction_audits.total;document.getElementById('rate').textContent=(d.prediction_audits.last_15m_fraud_rate*100).toFixed(2)+'%';document.getElementById('events').textContent=d.stream.persisted_unique_events;document.getElementById('drift').textContent=d.drift.status;const list=document.getElementById('alerts');list.replaceChildren();if(!d.alerts.length){const li=document.createElement('li');li.textContent='No current review items';list.append(li)}else for(const a of d.alerts){const li=document.createElement('li');li.textContent=a.severity.toUpperCase()+': '+a.message;list.append(li)}document.getElementById('updated').textContent='Updated '+d.generated_at_utc}catch(e){document.getElementById('model').textContent='Monitoring unavailable';document.getElementById('updated').textContent=String(e)}}
refresh();setInterval(refresh,15000);
</script></body></html>"""
