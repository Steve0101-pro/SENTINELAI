# SentinelAI

ULB credit-card fraud prediction API with local Stage 1 PostgreSQL and Stage 2 streaming, experiment tracking, orchestration, dashboard, and monitoring foundations. The Stage 2 additions remain local-development infrastructure; Azure and IEEE-CIS are intentionally out of scope.

## Start the local stack

Copy `.env.example` to `.env`, replace the API key and local passwords, then run:

```powershell
docker compose up --build
```

Services (when Docker Compose is installed and the containers start successfully):

- API and dashboard: `http://localhost:8000` and `/dashboard`
- PostgreSQL: `localhost:5432`
- Kafka 3.9.1 in single-node KRaft mode: `localhost:9094` (no ZooKeeper), with a Compose consumer persisting unique events
- MLflow: `http://localhost:5000`
- Airflow standalone UI: `http://localhost:8080` (initial local credentials are printed by Airflow)
- Prometheus: `http://localhost:9090`
- Grafana: `http://localhost:3000` (local credentials from `.env`)

The API retains `GET /health`, `GET /ready`, and authenticated `POST /v1/predict`. Aggregate operational data is available at `GET /monitoring/summary` and Prometheus exposition at `GET /metrics`. No raw ULB feature vectors are written to the prediction audit table. The dashboard is intended for a trusted local machine; do not expose this Compose stack publicly.

## Synthetic Kafka replay

Generate a synthetic event CSV using the existing schema, then replay it to the local broker:

```powershell
.venv\Scripts\python.exe scripts\generate_data.py --transactions 100 --output ml\data\raw\synthetic_transactions.csv
.venv\Scripts\python.exe scripts\replay_transactions.py --input ml\data\raw\synthetic_transactions.csv
.venv\Scripts\python.exe scripts\consume_transactions.py --max-messages 100
```

`KAFKA_BOOTSTRAP_SERVERS` defaults to `localhost:9094`; the default topic is `sentinelai.transactions.v1`. The producer serializes the existing `synthetic.schemas.Transaction` event and uses its transaction ID as Kafka key. Consumer writes are committed to PostgreSQL/SQLite with a unique transaction-ID key before Kafka offsets are committed. Replaying the same event is idempotent; reusing an ID with different content fails visibly. This Stage 2 consumer persists/validates events and does not invoke the ULB model, because entity-rich synthetic events do not match the deployed anonymized ULB feature schema.

## MLflow and Airflow candidate workflow

Training scripts log the existing Logistic Regression and Random Forest candidates to MLflow; they do not train XGBoost/LightGBM. `airflow/dags/sentinelai_training.py` retrains the existing Logistic Regression candidate from the manifest-backed ULB splits, verifies split hashes, requires explicit validation precision/recall minima at DAG trigger time, logs/registers a model version as `pending`, and stops at a human approval gate. To unblock the final task, a reviewer must explicitly set the registered MLflow version tags `sentinelai.approval_status=approved`, `sentinelai.approved_by=<reviewer>`, and `sentinelai.approved_at=<UTC timestamp>`, then clear/retry that gate task. Registration or approval does not switch the API's model or authorize production deployment.

MLflow defaults to a local `mlruns` file store outside Compose and to the MLflow service inside Compose. The Compose MLflow service uses local SQLite metadata and a local artifact volume; this is not a highly available tracking backend.

## Monitoring and feature drift

The API dashboard shows aggregate audit counts, predicted fraud rates, unique consumed events, model artifact presence, and whether an Evidently report exists. `/monitoring/drift` reports availability only; it does not claim drift passed. Generate an informational report for entity-rich synthetic engineered features with:

```powershell
.venv\Scripts\python.exe scripts\run_drift_report.py --reference path\to\reference.parquet --current path\to\current.parquet
```

Reports are written under `artifacts/monitoring/drift/`. Grafana provisions a starter Prometheus dashboard. The included 10% predicted-fraud-rate watch rule is only a local example threshold and must be calibrated before operational use. The API intentionally avoids persisting raw ULB features, so no live ULB feature-drift claim is available from its audit records.

## Feature-store scope

Feast definitions and historical/online consumers remain in `feature_store/feature_repo` and `ml/features`. Existing tests cover point-in-time retrieval requests, online context construction, and shared model preprocessing. They do **not** establish end-to-end online/offline equality for rolling customer/merchant aggregates: the online path reads the latest materialized aggregate row, while an offline row for a later event includes the intervening transaction. The new regression test records this known mismatch. Do not treat synthetic Feast features as ULB model inputs or claim parity until stateful online aggregation is corrected and validated.

## Tests

```powershell
.venv\Scripts\python.exe -m pytest --basetemp=.pytest-run
```

This runs the existing regression suite and the focused streaming, MLflow approval, monitoring, and configuration tests. The `.pytest-run` directory is test scratch output; remove it after the run. Docker runtime behavior is only verified by successfully running Docker Compose commands on a machine with Docker available.
