import os

import pytest


httpx = pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from app.main import app

TEST_API_KEY = "test-api-key-for-sentinelai-api-tests-32"


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("SENTINELAI_API_KEY", TEST_API_KEY)
    return TestClient(app)


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_readiness_requires_a_configured_strong_key(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SENTINELAI_API_KEY")

    response = client.get("/ready")

    assert response.status_code == 503
    assert response.json() == {"status": "not_ready"}


def test_readiness_reports_ready_when_configured(client: TestClient) -> None:
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json() == {"status": "ready"}


def test_prediction_requires_api_key(client: TestClient) -> None:
    payload = {"Time": 0.0, **{f"V{i}": 0.0 for i in range(1, 29)}, "Amount": 0.0}

    response = client.post("/v1/predict", json=payload)

    assert response.status_code == 401


def test_prediction_with_scaled_ulb_fields(client: TestClient) -> None:
    payload = {"Time": 0.0, **{f"V{i}": 0.0 for i in range(1, 29)}, "Amount": 0.0}

    response = client.post(
        "/v1/predict",
        headers={"X-SentinelAI-Key": TEST_API_KEY},
        json=payload,
    )

    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in (0, 1)
    assert body["is_fraud"] is bool(body["prediction"])
    assert 0 <= body["probability"] <= 1
    assert body["threshold"] > 0


def test_nested_features_payload(client: TestClient) -> None:
    payload = {"features": {"Time": 0.0, **{f"V{i}": 0.0 for i in range(1, 29)}, "Amount": 0.0}}

    response = client.post(
        "/v1/predict",
        headers={"X-SentinelAI-Key": TEST_API_KEY},
        json=payload,
    )

    assert response.status_code == 200


def test_prediction_rejects_fractional_ulb_time(client: TestClient) -> None:
    payload = {"Time": 0.5, **{f"V{i}": 0.0 for i in range(1, 29)}, "Amount": 0.0}

    response = client.post(
        "/v1/predict",
        headers={"X-SentinelAI-Key": TEST_API_KEY},
        json=payload,
    )

    assert response.status_code == 422


def test_api_does_not_expose_interactive_docs(client: TestClient) -> None:
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404


def test_monitoring_dashboard_and_prometheus_endpoint(client: TestClient) -> None:
    summary = client.get("/monitoring/summary")
    assert summary.status_code == 200
    body = summary.json()
    assert body["model_health"] in {"ready", "unavailable"}
    assert "prediction_audits" in body
    assert "stream" in body
    assert body["drift"]["status"] in {"not_run", "unreadable", "report_available_review_required"}

    dashboard = client.get("/dashboard")
    assert dashboard.status_code == 200
    assert "SentinelAI monitoring" in dashboard.text
    assert "raw transaction data" in dashboard.text

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "sentinelai_predictions_total" in metrics.text
    assert "sentinelai_drift_report_available" in metrics.text
