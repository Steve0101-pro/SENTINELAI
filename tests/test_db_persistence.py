from pathlib import Path

import pytest
from sqlalchemy import select

import app.db.session as db_session
from app.db.models.prediction import PredictionAudit


@pytest.fixture
def prediction_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    database_url = f"sqlite:///{tmp_path / 'predictions.db'}"
    monkeypatch.setenv("DATABASE_URL", database_url)
    db_session._engine = None
    db_session._SessionLocal = None
    db_session.init_db()
    yield db_session.get_session_factory()
    db_session._engine.dispose()
    db_session._engine = None
    db_session._SessionLocal = None


def test_prediction_audit_is_persisted(prediction_db) -> None:
    from app.db.repositories.prediction import create_prediction_audit

    session = prediction_db()
    record = create_prediction_audit(
        session,
        model_name="LogisticRegression",
        model_version="e29557ddbdda",
        fraud_probability=0.75,
        predicted_label=1,
        is_fraud=True,
        threshold=0.9,
    )

    persisted = session.scalar(select(PredictionAudit).where(PredictionAudit.prediction_id == record.prediction_id))
    assert persisted is not None
    assert persisted.fraud_probability == pytest.approx(0.75)
    assert persisted.predicted_label == 1
    assert persisted.is_fraud is True
    session.close()


def test_database_ready_for_configured_sqlite(prediction_db) -> None:
    assert db_session.database_ready() is True
