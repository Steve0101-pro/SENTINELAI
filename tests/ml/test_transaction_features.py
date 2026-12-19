from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from ml.features.transactions import FEATURE_COLUMNS, engineer_transaction_features


def transaction(
    transaction_id: str,
    timestamp: datetime,
    *,
    customer_id: str = "customer-1",
    merchant_id: str = "merchant-1",
    amount: float = 10.0,
) -> dict[str, object]:
    return {
        "transaction_id": transaction_id,
        "customer_id": customer_id,
        "merchant_id": merchant_id,
        "merchant_category": "retail",
        "transaction_timestamp": timestamp.isoformat(),
        "amount": amount,
        "transaction_channel": "online",
        "location": "London",
        "customer_age_days": 365,
        "is_fraud": False,
        "label_timestamp": timestamp.isoformat(),
        "fraud_type": None,
    }


def test_engineer_transaction_features_builds_causal_rolling_features() -> None:
    start = datetime(2026, 1, 2, 23, 30, tzinfo=timezone.utc)
    frame = pd.DataFrame(
        [
            transaction("t2", start + timedelta(minutes=60), amount=20),
            transaction("t1", start, amount=10),
            transaction("t3", start + timedelta(minutes=60), amount=30),
            transaction("t4", start + timedelta(hours=24), amount=40),
            transaction("t5", start + timedelta(hours=25), amount=50),
        ]
    )

    result = engineer_transaction_features(frame).set_index("transaction_id")

    assert list(result.columns) == [
        "customer_id",
        "merchant_id",
        "transaction_timestamp",
        "label_timestamp",
        "is_fraud",
        *FEATURE_COLUMNS,
    ]
    assert result.loc["t1", "customer_transaction_count_last_1h"] == 0
    assert result.loc["t2", "customer_transaction_count_last_1h"] == 1
    assert result.loc["t2", "customer_amount_sum_last_1h"] == pytest.approx(10)
    assert result.loc["t3", "customer_transaction_count_last_1h"] == 1
    assert result.loc["t3", "customer_transaction_count_last_24h"] == 1
    assert result.loc["t3", "customer_seconds_since_previous"] == pytest.approx(3600)
    assert result.loc["t4", "customer_transaction_count_last_24h"] == 3
    assert result.loc["t5", "customer_transaction_count_last_24h"] == 3
    assert result.loc["t5", "customer_amount_sum_last_24h"] == pytest.approx(90)
    assert result.loc["t1", "transaction_hour"] == 23
    assert result.loc["t1", "transaction_day_of_week"] == 4
    assert result.loc["t1", "is_weekend"] == 0
    assert "fraud_type" not in result.columns


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda frame: frame.drop(columns="customer_id"), "missing columns"),
        (lambda frame: frame.assign(amount=float("inf")), "finite and greater than zero"),
        (lambda frame: frame.assign(transaction_id="same"), "must be unique"),
        (lambda frame: frame.assign(is_fraud=2), "labels must be binary"),
    ],
)
def test_engineer_transaction_features_rejects_invalid_input(
    mutate, message: str
) -> None:
    timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
    frame = mutate(
        pd.DataFrame(
            [
                transaction("t1", timestamp),
                transaction("t2", timestamp + timedelta(minutes=1)),
            ]
        )
    )

    with pytest.raises(ValueError, match=message):
        engineer_transaction_features(frame)
