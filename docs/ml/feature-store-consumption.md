# Offline and Online Feature Consumption

The Feast repository provides a point-in-time offline path for training-data
construction and a separate online path for inference:

1. Generate `feature_store/feature_repo/data/engineered_transactions.parquet`.
2. Register the definitions and materialize online features:

   ```powershell
   Set-Location feature_store\feature_repo
   ..\..\.venv\Scripts\feast.exe apply
   ..\..\.venv\Scripts\feast.exe materialize 2026-01-01T00:00:00 2026-02-01T00:00:00
   Set-Location ..\..
   ```

3. Retrieve point-in-time historical features and create model-ready datasets:

   ```powershell
   .venv\Scripts\python.exe scripts\prepare_model_data.py
   ```

The offline builder supplies each transaction's entity keys, event timestamp,
label timestamp, and fraud label to Feast. Feast's historical retrieval joins
each feature view as of that event timestamp. The resulting rows are split
chronologically (equal timestamps remain together) into train, validation, and
test partitions. Categorical fields are one-hot encoded; numeric fields are
median-imputed and standardized. The preprocessor is fitted on training data
only, then reused for validation, test, and online rows. The command writes
compressed `X`/`y` arrays, a reusable `preprocessor.json`, the joined historical
dataset, and a hash/row-count manifest under
`ml/data/processed/synthetic_model_data/`. It does not resample or rebalance
the data and does not fit a classifier.

At inference, `OnlineFeatureProvider` combines request-time transaction
context (amount, channel, merchant category, location, and timestamp-derived
features) with the latest customer and merchant features from Feast's online
store. It intentionally does not query transaction-context features by the
new transaction ID, which is not yet materialized. `get_model_input()` applies
the same training-fitted preprocessor:

```python
from ml.inference.features import OnlineFeatureProvider

provider = OnlineFeatureProvider.from_paths(
    "feature_store/feature_repo",
    "ml/data/processed/synthetic_model_data/preprocessor.json",
)
model_input = provider.get_model_input({
    "customer_id": "cust_00001",
    "merchant_id": "merch_0001",
    "transaction_timestamp": "2026-01-15T12:30:00Z",
    "amount": 49.95,
    "merchant_category": "retail",
    "transaction_channel": "online",
    "location": "London",
})
```

This local setup is a development implementation, not a cloud deployment.
This feature repository currently consumes the entity-rich synthetic source.
ULB remains a separate prepared dataset because its anonymized schema has no
customer or merchant keys; no such entities are inferred or fabricated.
The checked-in synthetic sample may be too small or contain no fraud examples;
review the output label counts before fitting or evaluating any fraud model.
An actual estimator, imbalance strategies, and model metrics remain the next
modeling work after this preparation stage.


## Online/offline history parity status

The tests do not establish end-to-end parity of rolling entity features. Offline feature rows for an event include all earlier events in the trailing window; the current online provider returns the latest materialized customer/merchant row, whose aggregates exclude that materialized event itself. For example, the online values at `t2` can still be the row materialized at `t1` and therefore omit `t1`. The focused regression test preserves this known mismatch. Do not claim parity or serve these rolling fields as production-ready until online state is updated from the full required event history and an actual Feast-backed parity test passes.
