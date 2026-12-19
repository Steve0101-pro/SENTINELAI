# ULB Credit Card Data Preparation

The raw ULB dataset is expected at `ml/data/raw/creditcard.csv`. The loader
validates the expected `Time`, `V1`-`V28`, `Amount`, and `Class` columns,
rejects duplicate headers, reports invalid numeric row indexes, requires
finite numeric values, enforces integer non-negative `Time`, non-negative
`Amount`, and binary `Class`.

Prepare chronological train, validation, and test CSVs with:

```powershell
.venv\Scripts\python.exe scripts\prepare_ulb.py
```

By default, the script reads the raw CSV and writes the splits and a manifest
under `ml/data/processed/ulb/`. It does not modify the raw dataset. The rows
are sorted by `Time` before splitting (requested fractions: 70% train, 15%
validation, 15% test). Boundaries move to the nearest timestamp-group boundary,
so transactions with the same `Time` are never separated across partitions;
actual partition sizes can therefore differ slightly from the requested
fractions. Only `Time` and `Amount` are standardized; their mean and population
standard deviation are learned from training data and reused for validation
and test. The PCA-derived `V1`-`V28` features remain unchanged.

The manifest records the input SHA-256, feature schema, split method, timestamp
ranges, class counts/rates, scaling parameters, and output SHA-256 hashes. Each
CSV and the manifest are written through a temporary file and atomically
replaced to avoid leaving partially written individual artifacts.

The prepared splits are persisted under `ml/data/processed/ulb/`. Once they
exist, train the first specified model baseline with:

```powershell
.venv\Scripts\python.exe scripts\train_logistic_regression.py
```

The baseline uses `class_weight="balanced"` during training only; it does not
resample validation or test data. It selects an F1-maximizing decision
threshold using validation predictions, then evaluates the test split once at
that fixed threshold. Model and metric artifacts are written to
`artifacts/models/logistic_regression_ulb.joblib` and
`artifacts/metrics/logistic_regression_ulb.json`. The report includes precision,
recall, F1, ROC-AUC, average precision (PR-AUC), confusion matrices, input
manifest provenance, and artifact checksum. Do not select thresholds or alter
the model based on test metrics.
