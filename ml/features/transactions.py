from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = (
    "transaction_id",
    "customer_id",
    "merchant_id",
    "merchant_category",
    "transaction_timestamp",
    "amount",
    "transaction_channel",
    "location",
    "customer_age_days",
    "is_fraud",
    "label_timestamp",
)

FEATURE_COLUMNS = (
    "merchant_category",
    "transaction_channel",
    "location",
    "transaction_hour",
    "transaction_day_of_week",
    "is_weekend",
    "amount_log1p",
    "customer_age_days",
    "customer_seconds_since_previous",
    "customer_transaction_count_last_1h",
    "customer_transaction_count_last_24h",
    "customer_amount_sum_last_1h",
    "customer_amount_sum_last_24h",
    "merchant_transaction_count_last_1h",
    "merchant_transaction_count_last_24h",
)

WINDOWS_NS = {
    "1h": 60 * 60 * 1_000_000_000,
    "24h": 24 * 60 * 60 * 1_000_000_000,
}


def _validate_transactions(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        raise ValueError("Transaction dataset is empty")
    if not frame.columns.is_unique:
        raise ValueError("Transaction dataset contains duplicate columns")

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in frame]
    if missing_columns:
        raise ValueError(f"Transaction dataset is missing columns: {missing_columns}")

    data = frame.loc[:, REQUIRED_COLUMNS].copy()
    for column in ("transaction_id", "customer_id", "merchant_id"):
        if data[column].isna().any() or data[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Transaction {column} values must be non-empty")
        data[column] = data[column].astype(str)

    if data["transaction_id"].duplicated().any():
        raise ValueError("Transaction IDs must be unique")

    data["transaction_timestamp"] = pd.to_datetime(
        data["transaction_timestamp"], utc=True, errors="coerce"
    )
    data["label_timestamp"] = pd.to_datetime(
        data["label_timestamp"], utc=True, errors="coerce"
    )
    if data[["transaction_timestamp", "label_timestamp"]].isna().any().any():
        raise ValueError("Transaction and label timestamps must be valid and non-missing")

    data["amount"] = pd.to_numeric(data["amount"], errors="coerce")
    amounts = data["amount"].to_numpy(dtype=np.float64)
    if not np.isfinite(amounts).all() or (amounts <= 0).any():
        raise ValueError("Transaction amounts must be finite and greater than zero")

    data["customer_age_days"] = pd.to_numeric(data["customer_age_days"], errors="coerce")
    ages = data["customer_age_days"].to_numpy(dtype=np.float64)
    if (
        not np.isfinite(ages).all()
        or (ages < 0).any()
        or not np.equal(ages, np.floor(ages)).all()
    ):
        raise ValueError("Customer age in days must be a non-negative integer")
    data["customer_age_days"] = data["customer_age_days"].astype("int64")

    if not data["is_fraud"].isin([True, False, 0, 1]).all():
        raise ValueError("Fraud labels must be binary")
    data["is_fraud"] = data["is_fraud"].astype(bool)

    for column in ("merchant_category", "transaction_channel", "location"):
        if data[column].isna().any() or data[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Transaction {column} values must be non-empty")
        data[column] = data[column].astype(str)

    return data


def _add_entity_history_features(
    data: pd.DataFrame,
    entity_column: str,
    prefix: str,
    event_time_ns: np.ndarray,
    amounts: np.ndarray,
) -> None:
    """Add strictly prior rolling counts/sums and elapsed time per entity."""
    seconds_since_previous = np.full(len(data), np.nan, dtype=np.float64)
    window_counts = {
        window: np.zeros(len(data), dtype=np.int64) for window in WINDOWS_NS
    }
    window_amounts = {
        window: np.zeros(len(data), dtype=np.float64)
        for window in WINDOWS_NS
        if entity_column == "customer_id"
    }

    for positions in data.groupby(entity_column, sort=False).indices.values():
        positions = np.asarray(positions, dtype=np.int64)
        entity_times = event_time_ns[positions]
        entity_amounts = amounts[positions]
        prefix_amounts = np.concatenate(([0.0], np.cumsum(entity_amounts)))

        left = 0
        previous_distinct_time: int | None = None
        while left < len(entity_times):
            right = left + 1
            while right < len(entity_times) and entity_times[right] == entity_times[left]:
                right += 1

            current_time = int(entity_times[left])
            elapsed = (
                np.nan
                if previous_distinct_time is None
                else (current_time - previous_distinct_time) / 1_000_000_000
            )
            seconds_since_previous[positions[left:right]] = elapsed
            previous_distinct_time = current_time

            for window, window_ns in WINDOWS_NS.items():
                lower_bound = np.searchsorted(
                    entity_times, entity_times[left] - window_ns, side="left"
                )
                upper_bound = left
                window_counts[window][positions[left:right]] = upper_bound - lower_bound
                if entity_column == "customer_id":
                    summed = prefix_amounts[upper_bound] - prefix_amounts[lower_bound]
                    window_amounts[window][positions[left:right]] = summed

            left = right

    if entity_column == "customer_id":
        data[f"{prefix}_seconds_since_previous"] = seconds_since_previous
        for window in WINDOWS_NS:
            data[f"{prefix}_transaction_count_last_{window}"] = window_counts[window]
            data[f"{prefix}_amount_sum_last_{window}"] = window_amounts[window]
    else:
        for window in WINDOWS_NS:
            data[f"{prefix}_transaction_count_last_{window}"] = window_counts[window]


def engineer_transaction_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Build leakage-safe, timestamped features from synthetic transaction events."""
    data = _validate_transactions(frame)
    data["__input_order"] = np.arange(len(data), dtype=np.int64)
    data = data.sort_values("transaction_timestamp", kind="mergesort").reset_index(drop=True)

    timestamp = data["transaction_timestamp"]
    event_time_ns = timestamp.astype("int64").to_numpy()
    amounts = data["amount"].to_numpy(dtype=np.float64)

    data["transaction_hour"] = timestamp.dt.hour.astype("int64")
    data["transaction_day_of_week"] = timestamp.dt.dayofweek.astype("int64")
    data["is_weekend"] = timestamp.dt.dayofweek.isin([5, 6]).astype("int64")
    data["amount_log1p"] = np.log1p(data["amount"])

    _add_entity_history_features(
        data, "customer_id", "customer", event_time_ns, amounts
    )
    _add_entity_history_features(
        data, "merchant_id", "merchant", event_time_ns, amounts
    )

    output_columns = [
        "transaction_id",
        "customer_id",
        "merchant_id",
        "transaction_timestamp",
        "label_timestamp",
        "is_fraud",
        *FEATURE_COLUMNS,
        "__input_order",
    ]
    return (
        data.loc[:, output_columns]
        .sort_values("__input_order", kind="mergesort")
        .drop(columns="__input_order")
        .reset_index(drop=True)
    )
