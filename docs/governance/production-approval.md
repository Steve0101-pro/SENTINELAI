# Production readiness and approval

Run the machine readiness check from the repository root using the project
environment:

```powershell
.venv\Scripts\python.exe scripts\production_readiness.py
```

For local API checks, make a strong `SENTINELAI_API_KEY` available to the
process through an approved secret manager; do not put the key in source
control or the command text. The check verifies the 32-character minimum used
by the API, but the environment variable alone does not establish production
secret management.

The checker verifies the SHA-256 hashes of the prepared ULB train, validation,
and test splits against `ml/data/processed/ulb/manifest.json`; confirms the
Logistic Regression and Random Forest model/report hashes and split-manifest
provenance; runs the complete pytest suite; imports PyArrow and its native
dependencies and Feast; checks the API key length; and evaluates the baseline
test metrics against these provisional engineering thresholds:

| Metric | Minimum |
|---|---:|
| Precision | 0.90 |
| Recall | 0.60 |
| F1 | 0.75 |
| ROC-AUC | 0.95 |
| PR-AUC (average precision) | 0.70 |

These thresholds are not a business-approved fraud-risk policy. The machine
report also shows validation and test metrics for both candidates; test-set
metrics are evidence only, not a basis for model selection.

The Logistic Regression and Random Forest reports currently reference the same
ULB holdout. Since both candidates have been evaluated on it, that holdout is
not independent for selecting between them. A fresh, untouched holdout or
prospective evaluation is required before promotion.

The required production controls and their evidence references are recorded
in [`production-evidence.json`](./production-evidence.json). A control passes
only when its status is `verified`, its evidence reference is non-empty, and a
verifier is named. Do not mark controls verified until the underlying evidence
has been reviewed. The current entries are intentionally unverified.

The API currently serves the Logistic Regression ULB model and expects ULB
`Time`, `Amount`, and precomputed `V1`–`V28` features. This does not demonstrate
parity with the online Feast feature path or a production transaction source.
Domain-representative data, online/offline feature parity, a fresh holdout,
and an approved operating-threshold policy are all release gates.

The checker writes `artifacts/reports/production_approval.json` and
`artifacts/reports/production_approval.md`. A `NO-GO` result includes
machine-check blockers and exits nonzero. The API key value is never written
to either report; no external secrets should be added to the repository.

`GO` means only that the configured machine checks and recorded production
evidence passed. It is not formal production approval. The JSON always records
`human_approval={approved:false,approver:null,approved_at:null}` and
`formal_approval=false`. An authorized human must complete the organization’s
separate production-approval process before deployment. `NO-GO` means no
formal approval and requires resolving the listed blockers before reassessment.
