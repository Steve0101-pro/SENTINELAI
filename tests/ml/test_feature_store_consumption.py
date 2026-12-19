from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ml.features.store import (
    OFFLINE_FEATURE_REFS,
    ONLINE_FEATURE_REFS,
    build_online_feature_frame,
    retrieve_historical_features,
)
from ml.features.transactions import FEATURE_COLUMNS
from ml.training.data import (
    ModelPreprocessor,
    prepare_model_data,
    transform_online_features,
)


class FakeRetrievalJob:
    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame

    def to_df(self) -> pd.DataFrame:
        return self.frame.copy()


class FakeFeatureStore:
    def __init__(self, offline: pd.DataFrame, online: pd.DataFrame) -> None:
        self.offline = offline
        self.online = online
        self.historical_args: dict[str, Any] | None = None
        self.online_args: dict[str, Any] | None = None

    def get_historical_features(self, **kwargs: Any) -> FakeRetrievalJob:
        self.historical_args = kwargs
        return FakeRetrievalJob(self.offline)

    def get_online_features(self, **kwargs: Any) -> FakeRetrievalJob:
        self.online_args = kwargs
        return FakeRetrievalJob(self.online)


def sample_historical_frame(rows: int = 40) -> pd.DataFrame:
    timestamps = pd.date_range("2026-01-01", periods=rows, freq="min", tz="UTC")
    frame: dict[str, object] = {
        "transaction_id": [f"txn-{index}" for index in range(rows)],
        "customer_id": [f"customer-{index % 4}" for index in range(rows)],
        "merchant_id": [f"merchant-{index % 3}" for index in range(rows)],
        "event_timestamp": timestamps,
        "label_timestamp": timestamps + pd.to_timedelta(1, unit="h"),
        "is_fraud": np.array([index % 7 == 0 for index in range(rows)], dtype=np.int8),
        "merchant_category": ["retail" if index % 2 else "travel" for index in range(rows)],
        "transaction_channel": ["online"] * rows,
        "location": ["London"] * rows,
        **{
            feature: np.arange(rows, dtype=np.float64)
            for feature in FEATURE_COLUMNS
            if feature not in {
                "merchant_category",
                "transaction_channel",
                "location",
                "customer_seconds_since_previous",
            }
        },
        "customer_seconds_since_previous": [
            np.nan if index == 0 else float(index * 60) for index in range(rows)
        ],
    }
    return pd.DataFrame(frame)


def test_offline_retrieval_uses_feast_point_in_time_join(tmp_path: Path) -> None:
    source = sample_historical_frame(3).rename(
        columns={"event_timestamp": "transaction_timestamp"}
    )
    source_path = tmp_path / "engineered.parquet"
    source.to_parquet(source_path, index=False)
    retrieved = source.rename(columns={"transaction_timestamp": "event_timestamp"})
    fake = FakeFeatureStore(retrieved, pd.DataFrame())

    result = retrieve_historical_features(fake, source_path)

    assert fake.historical_args is not None
    assert fake.historical_args["features"] == list(OFFLINE_FEATURE_REFS)
    assert "event_timestamp" in fake.historical_args["entity_df"]
    assert "is_fraud" in result
    assert result["transaction_id"].tolist() == source["transaction_id"].tolist()


def test_online_retrieval_combines_request_context_and_entity_features() -> None:
    online = pd.DataFrame(
        [
            {
                "customer_id": "customer-1",
                "merchant_id": "merchant-1",
                "customer_age_days": 120,
                "customer_seconds_since_previous": 300.0,
                "customer_transaction_count_last_1h": 2,
                "customer_transaction_count_last_24h": 5,
                "customer_amount_sum_last_1h": 25.0,
                "customer_amount_sum_last_24h": 100.0,
                "merchant_transaction_count_last_1h": 8,
                "merchant_transaction_count_last_24h": 20,
            }
        ]
    )
    fake = FakeFeatureStore(pd.DataFrame(), online)
    request = {
        "customer_id": "customer-1",
        "merchant_id": "merchant-1",
        "transaction_timestamp": "2026-01-03T12:30:00Z",
        "amount": 10.0,
        "merchant_category": "retail",
        "transaction_channel": "online",
        "location": "London",
    }

    result = build_online_feature_frame(fake, request)

    assert fake.online_args is not None
    assert fake.online_args["features"] == list(ONLINE_FEATURE_REFS)
    assert fake.online_args["entity_rows"] == [
        {"customer_id": "customer-1", "merchant_id": "merchant-1"}
    ]
    assert list(result.columns) == list(FEATURE_COLUMNS)
    assert result.loc[0, "customer_transaction_count_last_1h"] == 2
    assert result.loc[0, "transaction_hour"] == 12
    assert result.loc[0, "amount_log1p"] == pytest.approx(np.log1p(10))


def test_model_preprocessor_fits_train_and_transforms_online_rows() -> None:
    frame = sample_historical_frame()
    prepared = prepare_model_data(frame)
    online = frame.loc[[0], list(FEATURE_COLUMNS)].copy()
    online.loc[:, "merchant_category"] = "previously-unseen-category"

    transformed = transform_online_features(prepared.preprocessor, online)

    assert transformed.shape == (1, len(prepared.feature_names))
    restored = ModelPreprocessor.from_dict(prepared.preprocessor.to_dict())
    np.testing.assert_array_equal(
        transformed, restored.transform(online.loc[:, FEATURE_COLUMNS])
    )
    assert prepared.preprocessor.numeric_means["amount_log1p"] == pytest.approx(13.5)
    assert len(prepared.train) + len(prepared.validation) + len(prepared.test) == len(frame)
    assert prepared.train["event_timestamp"].max() < prepared.validation[
        "event_timestamp"
    ].min()
    assert prepared.validation["event_timestamp"].max() < prepared.test[
        "event_timestamp"
    ].min()


def test_chronological_model_splits_keep_tied_timestamps_together() -> None:
    frame = sample_historical_frame(40)
    frame["event_timestamp"] = [
        datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=index // 2)
        for index in range(len(frame))
    ]

    prepared = prepare_model_data(frame)
    partitions = (prepared.train, prepared.validation, prepared.test)
    timestamp_sets = [set(partition["event_timestamp"]) for partition in partitions]

    assert timestamp_sets[0].isdisjoint(timestamp_sets[1])
    assert timestamp_sets[0].isdisjoint(timestamp_sets[2])
    assert timestamp_sets[1].isdisjoint(timestamp_sets[2])


def test_latest_online_history_row_does_not_prove_current_event_offline_parity() -> None:
    from ml.features.transactions import engineer_transaction_features

    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    source = pd.DataFrame([
        {
            "transaction_id": "t1", "customer_id": "c1", "merchant_id": "m1",
            "merchant_category": "retail", "transaction_timestamp": start.isoformat(),
            "amount": 10.0, "transaction_channel": "online", "location": "London",
            "customer_age_days": 10, "is_fraud": False, "label_timestamp": start.isoformat(),
        },
        {
            "transaction_id": "t2", "customer_id": "c1", "merchant_id": "m1",
            "merchant_category": "retail", "transaction_timestamp": (start + timedelta(minutes=1)).isoformat(),
            "amount": 20.0, "transaction_channel": "online", "location": "London",
            "customer_age_days": 10, "is_fraud": False, "label_timestamp": (start + timedelta(minutes=1)).isoformat(),
        },
    ])
    offline = engineer_transaction_features(source).set_index("transaction_id")
    latest_online_row = offline.loc[["t1"], [
        "customer_age_days", "customer_seconds_since_previous",
        "customer_transaction_count_last_1h", "customer_transaction_count_last_24h",
        "customer_amount_sum_last_1h", "customer_amount_sum_last_24h",
        "merchant_transaction_count_last_1h", "merchant_transaction_count_last_24h",
    ]].reset_index(drop=True)
    store = FakeFeatureStore(pd.DataFrame(), latest_online_row)

    online = build_online_feature_frame(store, {
        "customer_id": "c1", "merchant_id": "m1",
        "transaction_timestamp": (start + timedelta(minutes=1)).isoformat(),
        "amount": 20.0, "merchant_category": "retail",
        "transaction_channel": "online", "location": "London",
    })

    # Feast returns the latest materialized row, whose aggregates exclude t1 itself.
    # The offline features for t2 include t1, so full entity-history parity is not established.
    assert offline.loc["t2", "customer_transaction_count_last_1h"] == 1
    assert online.loc[0, "customer_transaction_count_last_1h"] == 0
