# ULB Logistic Regression Baseline

The baseline is trained only from the prepared ULB train split. First create
the validated chronological splits:

```powershell
.venv\Scripts\python.exe scripts\prepare_ulb.py
```

Then train and evaluate Logistic Regression:

```powershell
.venv\Scripts\python.exe scripts\train_logistic_regression.py
```

The baseline uses the existing train-fitted scaling for `Time` and `Amount`;
the ULB PCA-derived `V1`-`V28` features are unchanged. `class_weight="balanced"`
is applied inside the estimator and uses training labels only. Validation and
test remain in their original class distribution. The decision threshold is
selected by maximum F1 on validation, and the test split is evaluated once at
that fixed threshold. Test results are not used for threshold selection.

Metrics include accuracy, precision, recall, F1, ROC-AUC, average precision
(PR-AUC), and the TN/FP/FN/TP confusion matrix. Results and provenance are
written to:

- `artifacts/models/logistic_regression_ulb.joblib`
- `artifacts/metrics/logistic_regression_ulb.json`

The report contains training class counts, validation metrics at the default
0.5 threshold and selected threshold, final test metrics, split-manifest hash,
and model checksum. This is a reproducible baseline, not a production model
approval; later model comparisons must use the same fixed chronological split
and evaluation policy.
