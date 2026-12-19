from datetime import timedelta

from feast import Entity, FeatureService, FeatureView, Field, FileSource
from feast.data_format import ParquetFormat
from feast.types import Float64, Int64, String
from feast.value_type import ValueType

customer = Entity(name="customer", join_keys=["customer_id"], value_type=ValueType.STRING)
merchant = Entity(name="merchant", join_keys=["merchant_id"], value_type=ValueType.STRING)
transaction = Entity(name="transaction", join_keys=["transaction_id"], value_type=ValueType.STRING)

engineered_transactions_source = FileSource(
    name="engineered_transactions_source",
    path="data/engineered_transactions.parquet",
    file_format=ParquetFormat(),
    timestamp_field="transaction_timestamp",
)

transaction_context_features = FeatureView(
    name="transaction_context_features",
    entities=[transaction],
    ttl=timedelta(days=30),
    schema=[
        Field(name="merchant_category", dtype=String),
        Field(name="transaction_channel", dtype=String),
        Field(name="location", dtype=String),
        Field(name="transaction_hour", dtype=Int64),
        Field(name="transaction_day_of_week", dtype=Int64),
        Field(name="is_weekend", dtype=Int64),
        Field(name="amount_log1p", dtype=Float64),
    ],
    online=True,
    source=engineered_transactions_source,
    tags={"stage": "feature-engineering", "source": "synthetic-transactions"},
)

customer_behavior_features = FeatureView(
    name="customer_behavior_features",
    entities=[customer],
    ttl=timedelta(days=30),
    schema=[
        Field(name="customer_age_days", dtype=Int64),
        Field(name="customer_seconds_since_previous", dtype=Float64),
        Field(name="customer_transaction_count_last_1h", dtype=Int64),
        Field(name="customer_transaction_count_last_24h", dtype=Int64),
        Field(name="customer_amount_sum_last_1h", dtype=Float64),
        Field(name="customer_amount_sum_last_24h", dtype=Float64),
    ],
    online=True,
    source=engineered_transactions_source,
    tags={"stage": "feature-engineering", "entity": "customer"},
)

merchant_activity_features = FeatureView(
    name="merchant_activity_features",
    entities=[merchant],
    ttl=timedelta(days=30),
    schema=[
        Field(name="merchant_transaction_count_last_1h", dtype=Int64),
        Field(name="merchant_transaction_count_last_24h", dtype=Int64),
    ],
    online=True,
    source=engineered_transactions_source,
    tags={"stage": "feature-engineering", "entity": "merchant"},
)

fraud_detection_v1 = FeatureService(
    name="fraud_detection_v1",
    features=[
        transaction_context_features,
        customer_behavior_features,
        merchant_activity_features,
    ],
)
