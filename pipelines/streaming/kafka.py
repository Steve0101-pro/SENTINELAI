from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Protocol

from synthetic.schemas import Transaction


DEFAULT_TOPIC = "sentinelai.transactions.v1"


class ProducerProtocol(Protocol):
    def produce(self, topic: str, **kwargs: Any) -> None: ...

    def poll(self, timeout: float) -> int: ...

    def flush(self, timeout: float | None = None) -> int: ...


def serialize_transaction(event: Transaction) -> tuple[bytes, bytes]:
    """Return the stable transaction key and original Pydantic event schema."""
    return event.transaction_id.encode("utf-8"), event.model_dump_json().encode("utf-8")


def build_producer(bootstrap_servers: str) -> Any:
    try:
        from confluent_kafka import Producer
    except ImportError as error:
        raise RuntimeError("Install the pinned confluent-kafka dependency to publish") from error
    return Producer(
        {
            "bootstrap.servers": bootstrap_servers,
            "acks": "all",
            "enable.idempotence": True,
            "delivery.timeout.ms": 120000,
        }
    )


def publish_transactions(
    producer: ProducerProtocol,
    events: Iterable[Transaction],
    *,
    topic: str = DEFAULT_TOPIC,
) -> int:
    failures: list[str] = []
    published = 0

    def on_delivery(error: Any, message: Any) -> None:
        if error is not None:
            failures.append(str(error))

    for event in events:
        key, value = serialize_transaction(event)
        producer.produce(topic, key=key, value=value, on_delivery=on_delivery)
        producer.poll(0)
        published += 1
    remaining = producer.flush(30)
    if remaining:
        raise TimeoutError(f"Kafka producer could not deliver {remaining} queued messages")
    if failures:
        raise RuntimeError(f"Kafka delivery failed: {failures[0]}")
    return published
