from __future__ import annotations

import os
from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from app.db.repositories.events import record_transaction_event
from pipelines.streaming.kafka import DEFAULT_TOPIC
from synthetic.schemas import Transaction


def process_transaction_message(
    session: Session, payload: bytes | str, *, source_topic: str
) -> bool:
    """Validate the schema and persist once before a caller commits its offset."""
    event = Transaction.model_validate_json(payload)
    return record_transaction_event(session, event, source_topic=source_topic)


def run_consumer(
    session_factory: sessionmaker[Session],
    *,
    bootstrap_servers: str | None = None,
    topic: str = DEFAULT_TOPIC,
    group_id: str = "sentinelai-transaction-ingestion-v1",
    max_messages: int | None = None,
) -> int:
    try:
        from confluent_kafka import Consumer, KafkaError, KafkaException
    except ImportError as error:
        raise RuntimeError("Install the pinned confluent-kafka dependency to consume") from error

    consumer = Consumer(
        {
            "bootstrap.servers": bootstrap_servers or os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9094"),
            "group.id": group_id,
            "enable.auto.commit": False,
            "auto.offset.reset": "earliest",
        }
    )
    consumer.subscribe([topic])
    processed = 0
    try:
        while max_messages is None or processed < max_messages:
            message = consumer.poll(1.0)
            if message is None:
                continue
            error = message.error()
            if error is not None:
                if error.code() == KafkaError._PARTITION_EOF:
                    continue
                raise KafkaException(error)
            with session_factory() as session:
                process_transaction_message(
                    session, message.value(), source_topic=message.topic()
                )
            # Commit only after the durable unique-key write; replay after a crash is safe.
            consumer.commit(message=message, asynchronous=False)
            processed += 1
    finally:
        consumer.close()
    return processed
