# Transaction Feature Engineering

The feature-engineering stage currently operates on the synthetic transaction
schema, which has customer and merchant identifiers. The anonymized ULB dataset
does not contain those entities, so customer- and merchant-history features are
not fabricated for it.

Generate synthetic input with `scripts/generate_data.py`, then build the
timestamped feature dataset:

```powershell
.venv\Scripts\python.exe scripts\engineer_features.py
```

By default the command reads
`ml/data/raw/synthetic_transactions.csv` and atomically writes
`feature_store/feature_repo/data/engineered_transactions.parquet`. Override
`--input` or `--output` to use another source or destination.

Features include UTC hour/day/weekend, log-transformed amount, customer age,
elapsed time since the customer's previous transaction, customer transaction
counts and amount sums over trailing one- and 24-hour windows, and merchant
transaction counts over those windows. Rolling windows include events exactly
at the lower time boundary and exclude the current event and all events with
the same timestamp. This avoids using simultaneous or future transactions as
history. Counts and sums use only transactions present in the input batch.

The Parquet dataset keeps transaction/customer/merchant keys, event and label
timestamps, and `is_fraud` for training labels. It does not expose
`fraud_type` or other source-only identifiers as model features. Feast feature
definitions are in `feature_store/feature_repo/definitions/transactions.py`.
Apply them after producing the Parquet source:

```powershell
Set-Location feature_store\feature_repo
..\..\.venv\Scripts\feast.exe apply
```

The repository configures Feast's local provider, Parquet offline source, and
SQLite online store for development. It is not a cloud deployment.
