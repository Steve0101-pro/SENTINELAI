from sqlalchemy.orm import Session

from app.db.models.prediction import PredictionAudit


def create_prediction_audit(
    session: Session,
    *,
    model_name: str,
    model_version: str,
    fraud_probability: float,
    predicted_label: int,
    is_fraud: bool,
    threshold: float,
) -> PredictionAudit:
    record = PredictionAudit(
        model_name=model_name,
        model_version=model_version,
        fraud_probability=fraud_probability,
        predicted_label=predicted_label,
        is_fraud=is_fraud,
        threshold=threshold,
    )
    session.add(record)
    session.commit()
    session.refresh(record)
    return record
