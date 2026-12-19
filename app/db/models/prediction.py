import uuid
from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, Index, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class PredictionAudit(Base):
    __tablename__ = "prediction_audit"

    prediction_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    transaction_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    fraud_probability: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_label: Mapped[int] = mapped_column(nullable=False)
    is_fraud: Mapped[bool] = mapped_column(Boolean, nullable=False)
    threshold: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc)
    )


class ProcessedTransactionEvent(Base):
    __tablename__ = "processed_transaction_events"

    transaction_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    source_topic: Mapped[str] = mapped_column(String(128), nullable=False)
    payload_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    first_processed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc)
    )


Index("ix_prediction_audit_predicted_at", PredictionAudit.predicted_at)
Index("ix_prediction_audit_model_version", PredictionAudit.model_name, PredictionAudit.model_version)
Index("ix_processed_transaction_events_first_processed", ProcessedTransactionEvent.first_processed_at)
