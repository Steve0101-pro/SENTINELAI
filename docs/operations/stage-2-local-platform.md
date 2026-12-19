# Stage 2: local streaming, MLOps, and monitoring foundations

Stage 2 extends the existing local PostgreSQL/API stack. Compose uses a single-node Apache Kafka broker configured with KRaft roles (no ZooKeeper), MLflow with local SQLite metadata/artifact storage, Airflow standalone, Prometheus, and Grafana. These services are for local development and are not HA or production deployment configurations.

## Event replay and duplicate protection

The stream message schema is `synthetic.schemas.Transaction`; the producer emits Pydantic JSON unchanged, keyed by `transaction_id`. Replay uses the existing generated CSV. The consumer validates the same schema and stores transaction ID, source topic, content hash, and first-seen time in `processed_transaction_events`. This unique-key insert is committed before the Kafka message offset. If a process crashes after the database commit, replay sees the same hash and does not create another record. An identical ID with changed content raises `EventConflictError` rather than being silently dropped. This provides idempotent persistence, not exactly-once side effects in external systems.

## MLflow and approvals

Training scripts log metrics, the existing training report, a sklearn model, and the ULB split-manifest hash. `register_candidate` creates an MLflow model version with approval status `pending`; it never transitions a stage or sets approval. Airflow retraining verifies the split-file hashes against the existing manifest and trains the current Logistic Regression baseline. The DAG requires explicit minimum validation precision and recall parameters, then registers the candidate and checks the explicit reviewer/status/time tags. Failure at the manual gate is expected until a reviewer records approval and retries that task. No production deployment step is included.

## Operational endpoints

- `GET /dashboard`: local HTML view of aggregate operations data.
- `GET /monitoring/summary`: model artifact presence, persisted prediction/event counts, recent predicted fraud rate, drift report availability, and review alerts.
- `GET /monitoring/drift`: only reports whether an Evidently report exists and its row counts; availability is not a drift pass/fail.
- `GET /metrics`: database-backed gauges scraped by Prometheus.

The Grafana and Prometheus alert rules are starter foundations. The 10% fraud-rate threshold is not statistically calibrated. API audit rows deliberately contain no ULB feature vectors; the report generator operates on offline engineered synthetic feature datasets and cannot report live ULB feature drift.

## Feast parity evidence and limitation

Tests verify the separate Feast offline/online calls and shared fitted preprocessor, but those facts do not prove feature equality. A focused regression test demonstrates that the latest online entity row for event `t1` contains rolling counts excluding `t1`, while offline features for `t2` include it. Consequently, online/offline parity for entity-history aggregates remains unproven and should not be claimed. Stateful online aggregation with sufficient event history is needed before those features can be relied on for real-time serving.

## Scope and limitations

- ULB is the only supported supervised model dataset in this workflow; synthetic entities remain a separate feature-engineering/streaming example.
- No XGBoost/LightGBM, Azure resources, IEEE-CIS, automated approval, or API model promotion is added.
- Kafka persistence is at-least-once delivery with durable consumer idempotency, not transactional exactly-once processing across arbitrary side effects.
- The Airflow image uses a single-process sequential executor and local SQLite metadata.
- Change default passwords/API key and keep all mapped ports on trusted local hosts.
