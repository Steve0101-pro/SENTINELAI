from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_dockerfile_exists_and_uses_pinned_requirements() -> None:
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "python:3.13-slim" in dockerfile
    assert "pip install --no-cache-dir -r requirements.txt" in dockerfile
    assert "/health" in dockerfile


def test_compose_defines_stage_two_local_services_with_kraft_and_pinned_images() -> None:
    compose = yaml.safe_load((PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert {"api", "postgres", "kafka", "stream-consumer", "mlflow", "airflow", "prometheus", "grafana"} <= set(services)
    assert "zookeeper" not in services
    assert services["kafka"]["image"] == "apache/kafka:3.9.1"
    assert services["kafka"]["environment"]["KAFKA_PROCESS_ROLES"] == "broker,controller"
    assert services["kafka"]["environment"]["KAFKA_CONTROLLER_QUORUM_VOTERS"] == "1@kafka:9093"
    assert "postgres_data" in compose["volumes"]
    assert "kafka_data" in compose["volumes"]
    assert "mlflow_data" in compose["volumes"]
    assert "postgresql+psycopg://" in services["api"]["environment"]["DATABASE_URL"]
    assert services["api"]["environment"]["SENTINELAI_API_KEY"].startswith("${SENTINELAI_API_KEY:")
    assert services["airflow"]["command"] == "standalone"
    assert "AIRFLOW__CORE__EXECUTOR" in services["airflow"]["environment"]
