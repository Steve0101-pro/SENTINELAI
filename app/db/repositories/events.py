from __future__ import annotations

import hashlib

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models.prediction import ProcessedTransactionEvent
from synthetic.schemas import Transaction


class EventConflictError(ValueError):
    """An event ID was replayed with content different from its first delivery."""


def record_transaction_event(
    session: Session, event: Transaction, *, source_topic: str
) -> bool:
    """Persist an event once; return False for identical redelivery."""
    payload = event.model_dump_json().encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    existing = session.get(ProcessedTransactionEvent, event.transaction_id)
    if existing is not None:
        if existing.payload_sha256 != digest:
            raise EventConflictError(
                f"Transaction ID {event.transaction_id!r} was reused with different content"
            )
        return False

    session.add(
        ProcessedTransactionEvent(
            transaction_id=event.transaction_id,
            source_topic=source_topic,
            payload_sha256=digest,
        )
    )
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        existing = session.get(ProcessedTransactionEvent, event.transaction_id)
        if existing is None:
            raise
        if existing.payload_sha256 != digest:
            raise EventConflictError(
                f"Transaction ID {event.transaction_id!r} was reused with different content"
            )
        return False
    return True
