from __future__ import annotations

from datetime import datetime, timezone

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.db.models.prediction import Base, ProcessedTransactionEvent
from app.db.repositories.events import EventConflictError, record_transaction_event
from pipelines.streaming.kafka import publish_transactions, serialize_transaction
from synthetic.schemas import Transaction, TransactionChannel


def transaction(transaction_id: str = "txn-001", *, amount: float = 12.5) -> Transaction:
    return Transaction(
        transaction_id=transaction_id,
        customer_id="cust-1",
        account_id="acct-1",
        merchant_id="merchant-1",
        merchant_category="retail",
        transaction_timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        amount=amount,
        currency="USD",
        transaction_channel=TransactionChannel.ONLINE,
        device_id="device-1",
        location="London",
        customer_age_days=120,
        previous_transaction_timestamp=None,
        is_fraud=False,
        fraud_type=None,
        label_timestamp=None,
    )


def make_session_factory():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)


def test_kafka_serialization_preserves_transaction_schema_and_key() -> None:
    event = transaction()

    key, payload = serialize_transaction(event)
    decoded = Transaction.model_validate_json(payload)

    assert key == b"txn-001"
    assert decoded == event
    assert decoded.transaction_id == event.transaction_id


def test_replayed_events_are_durable_idempotent_and_conflicts_are_rejected() -> None:
    factory = make_session_factory()
    event = transaction()

    with factory() as session:
        assert record_transaction_event(session, event, source_topic="sentinelai.transactions.v1")
    with factory() as session:
        assert not record_transaction_event(session, event, source_topic="sentinelai.transactions.v1")
        rows = session.scalars(select(ProcessedTransactionEvent)).all()
        assert len(rows) == 1
    with factory() as session, pytest.raises(EventConflictError, match="different content"):
        record_transaction_event(session, transaction(amount=13), source_topic="sentinelai.transactions.v1")


class FakeProducer:
    def __init__(self) -> None:
        self.messages: list[tuple[str, bytes, bytes]] = []

    def produce(self, topic: str, **kwargs) -> None:
        self.messages.append((topic, kwargs["key"], kwargs["value"]))
        kwargs["on_delivery"](None, None)

    def poll(self, timeout: float) -> int:
        return 0

    def flush(self, timeout: float | None = None) -> int:
        return 0


def test_replay_publishes_all_events_and_reports_delivery_count() -> None:
    producer = FakeProducer()

    count = publish_transactions(producer, [transaction("a"), transaction("b")])

    assert count == 2
    assert [message[1] for message in producer.messages] == [b"a", b"b"]
