from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from ml.features.transactions import FEATURE_COLUMNS

OFFLINE_FEATURE_REFS = (
    "transaction_context_features:merchant_category",
    "transaction_context_features:transaction_channel",
    "transaction_context_features:location",
    "transaction_context_features:transaction_hour",
    "transaction_context_features:transaction_day_of_week",
    "transaction_context_features:is_weekend",
    "transaction_context_features:amount_log1p",
    "customer_behavior_features:customer_age_days",
    "customer_behavior_features:customer_seconds_since_previous",
    "customer_behavior_features:customer_transaction_count_last_1h",
    "customer_behavior_features:customer_transaction_count_last_24h",
    "customer_behavior_features:customer_amount_sum_last_1h",
    "customer_behavior_features:customer_amount_sum_last_24h",
    "merchant_activity_features:merchant_transaction_count_last_1h",
    "merchant_activity_features:merchant_transaction_count_last_24h",
)

ONLINE_FEATURE_REFS = tuple(
    feature_ref
    for feature_ref in OFFLINE_FEATURE_REFS
    if not feature_ref.startswith("transaction_context_features:")
)

HISTORICAL_METADATA_COLUMNS = (
    "transaction_id",
    "customer_id",
    "merchant_id",
    "event_timestamp",
    "label_timestamp",
    "is_fraud",
)


class RetrievalResult(Protocol):
    def to_df(self) -> pd.DataFrame: ...


class FeatureStoreClient(Protocol):
    def get_historical_features(
        self, entity_df: pd.DataFrame, features: list[str]
    ) -> RetrievalResult: ...

    def get_online_features(
        self, features: list[str], entity_rows: list[dict[str, str]]
    ) -> RetrievalResult: ...


def load_feature_store(repo_path: str | Path) -> Any:
    """Load a Feast feature store from an explicit repository directory."""
    repository = Path(repo_path).resolve()
    if not repository.is_dir():
        raise NotADirectoryError(f"Feast repository is not a directory: {repository}")
    if not (repository / "feature_store.yaml").is_file():
        raise FileNotFoundError(
            f"Feast configuration does not exist: {repository / 'feature_store.yaml'}"
        )
    try:
        from feast import FeatureStore
    except ImportError as error:
        raise RuntimeError(
            "Feast runtime dependencies could not be loaded; restore the pinned "
            "environment before online or offline feature retrieval"
        ) from error
    return FeatureStore(repo_path=str(repository))


def retrieve_historical_features(
    feature_store: FeatureStoreClient,
    engineered_transactions_path: str | Path,
) -> pd.DataFrame:
    """Join point-in-time offline features to labels and transaction keys."""
    source_path = Path(engineered_transactions_path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Engineered transaction file does not exist: {source_path}")

    source = pd.read_parquet(source_path)
    required = {
        "transaction_id",
        "customer_id",
        "merchant_id",
        "transaction_timestamp",
        "label_timestamp",
        "is_fraud",
    }
    missing = sorted(required.difference(source.columns))
    if missing:
        raise ValueError(f"Engineered transaction file is missing columns: {missing}")
    if source.empty:
        raise ValueError("Engineered transaction file is empty")
    if source["transaction_id"].isna().any() or source["transaction_id"].duplicated().any():
        raise ValueError("Engineered transactions must have unique, non-missing IDs")

    entity_frame = source.loc[
        :,
        [
            "transaction_id",
            "customer_id",
            "merchant_id",
            "transaction_timestamp",
            "label_timestamp",
            "is_fraud",
        ],
    ].rename(columns={"transaction_timestamp": "event_timestamp"})
    entity_frame["event_timestamp"] = pd.to_datetime(
        entity_frame["event_timestamp"], utc=True, errors="coerce"
    )
    entity_frame["label_timestamp"] = pd.to_datetime(
        entity_frame["label_timestamp"], utc=True, errors="coerce"
    )
    if entity_frame[["event_timestamp", "label_timestamp"]].isna().any().any():
        raise ValueError("Transaction event and label timestamps must be valid")
    if (entity_frame["label_timestamp"] < entity_frame["event_timestamp"]).any():
        raise ValueError("Label timestamps must not precede transaction event timestamps")
    if entity_frame["is_fraud"].isna().any() or not entity_frame["is_fraud"].isin(
        [True, False, 0, 1]
    ).all():
        raise ValueError("Training labels must be binary and non-missing")
    entity_frame["is_fraud"] = entity_frame["is_fraud"].astype("int8")

    retrieved = feature_store.get_historical_features(
        entity_df=entity_frame,
        features=list(OFFLINE_FEATURE_REFS),
    ).to_df()
    expected_columns = {
        *HISTORICAL_METADATA_COLUMNS,
        *FEATURE_COLUMNS,
    }
    missing_features = sorted(expected_columns.difference(retrieved.columns))
    if missing_features:
        raise ValueError(
            f"Feast historical retrieval is missing expected columns: {missing_features}"
        )
    if len(retrieved) != len(entity_frame):
        raise ValueError(
            "Feast historical retrieval changed row count: "
            f"expected {len(entity_frame)}, received {len(retrieved)}"
        )
    if retrieved["transaction_id"].duplicated().any():
        raise ValueError("Feast historical retrieval returned duplicate transaction IDs")
    if set(retrieved["transaction_id"].astype(str)) != set(
        entity_frame["transaction_id"].astype(str)
    ):
        raise ValueError("Feast historical retrieval changed the transaction ID set")

    return retrieved.loc[
        :, [*HISTORICAL_METADATA_COLUMNS, *FEATURE_COLUMNS]
    ].sort_values("event_timestamp", kind="mergesort").reset_index(drop=True)


def build_online_feature_frame(
    feature_store: FeatureStoreClient,
    transaction: Mapping[str, Any],
) -> pd.DataFrame:
    """Combine request-time context with the latest customer and merchant features."""
    required = {
        "customer_id",
        "merchant_id",
        "transaction_timestamp",
        "amount",
        "merchant_category",
        "transaction_channel",
        "location",
    }
    missing = sorted(required.difference(transaction))
    if missing:
        raise ValueError(f"Online transaction request is missing fields: {missing}")

    entity_ids: dict[str, str] = {}
    for key in ("customer_id", "merchant_id"):
        value = transaction[key]
        if value is None or not str(value).strip():
            raise ValueError(f"Online transaction {key} must be non-empty")
        entity_ids[key] = str(value)

    amount = pd.to_numeric(pd.Series([transaction["amount"]]), errors="coerce").iloc[0]
    if not np.isfinite(amount) or amount <= 0:
        raise ValueError("Online transaction amount must be finite and greater than zero")

    timestamp = pd.to_datetime(transaction["transaction_timestamp"], utc=True, errors="coerce")
    if pd.isna(timestamp):
        raise ValueError("Online transaction timestamp must be valid")

    request_categories: dict[str, str] = {}
    for key in ("merchant_category", "transaction_channel", "location"):
        value = transaction[key]
        if value is None or not str(value).strip():
            raise ValueError(f"Online transaction {key} must be non-empty")
        request_categories[key] = str(value)

    online_response = feature_store.get_online_features(
        features=list(ONLINE_FEATURE_REFS),
        entity_rows=[entity_ids],
    ).to_df()
    if len(online_response) != 1:
        raise ValueError(
            f"Feast online retrieval returned {len(online_response)} rows; expected one"
        )

    online_values = online_response.iloc[0].to_dict()
    context = {
        "merchant_category": request_categories["merchant_category"],
        "transaction_channel": request_categories["transaction_channel"],
        "location": request_categories["location"],
        "transaction_hour": int(timestamp.hour),
        "transaction_day_of_week": int(timestamp.dayofweek),
        "is_weekend": int(timestamp.dayofweek in (5, 6)),
        "amount_log1p": float(np.log1p(amount)),
    }
    values = {**context, **online_values}
    return pd.DataFrame([{column: values.get(column) for column in FEATURE_COLUMNS}])
