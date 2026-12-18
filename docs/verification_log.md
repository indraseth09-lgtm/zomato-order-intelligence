
# Verification Log

## Part E — Task 1: FastAPI

**Date:** 15 December 2026  
**Environment:** Windows, Python 3.12.10, project virtual environment

### Application startup

- ETA pipeline loaded successfully.
- Cancellation pipeline loaded successfully.
- Cancellation threshold loaded from `models/cancel_threshold.json`: `0.11`.
- Help-centre documents loaded: 18.

### Endpoint checks

| Endpoint | Test | Result |
|---|---|---|
| GET `/` | Welcome response | HTTP 200 |
| GET `/health` | Health status | HTTP 200 |
| GET `/info` | Model names, versions and features | HTTP 200 |
| POST `/predict/eta` | Valid order request | HTTP 200 |
| POST `/predict/cancel-risk` | Valid order request | HTTP 200 |
| POST `/support/ask` | Normal policy question | HTTP 200 |
| POST `/support/ask` | Prompt-injection attempt | HTTP 200, refused |

### Request validation

- `items=0`: HTTP 422.
- `weather="storm"`: HTTP 422.

### Training-serving parity

Five rows from `data/test.csv` were tested against the saved offline pipelines.

- ETA API predictions matched offline pipeline predictions within absolute tolerance `1e-9`.
- Cancellation probability API predictions matched offline pipeline probabilities within absolute tolerance `1e-9`.
- Both checks passed.

### Support guardrails

- Normal missing-item refund question answered with policy sources.
- Retrieval similarity: `0.6254332661628723`.
- Retrieval threshold: `0.25`.
- Prompt-injection attempt blocked by the input guard.
- Blocked request returned the standard refusal with no sources.
- Retrieval and generation were not run for the blocked request.

### Consolidated test result

Command:

```powershell
.\.venv\Scripts\python.exe tests\api_checks.py
```

Output:

```text
Starting API acceptance checks...
Health and info endpoints: PASS
Five-row ETA API/offline parity: PASS
Five-row cancellation API/offline parity: PASS
Invalid request validation (422): PASS
Normal support request: PASS
Support injection refusal: PASS

ALL API CHECKS PASSED
```

A Hugging Face unauthenticated-request warning appeared during local support-model loading. The models loaded successfully and all tests passed. No API token was configured or stored.
## Part E — Task 2: Packaging and local serving

**Date:** 15 December 2026

### Packaging files

- Root-level `Dockerfile` created.
- Uses `python:3.12-slim`.
- Installs dependencies before copying application code.
- Uses the PyTorch CPU package index to avoid CUDA dependencies.
- Exposes port 8000 and starts the application using Uvicorn.
- Root-level `.dockerignore` created to exclude virtual environments, Git files, notebooks, experiments, Chroma storage and logs.
- Runtime `data/` and `models/` directories remain included in the Docker build context.

### Docker availability

- `docker --version` was attempted.
- Docker was unavailable: PowerShell reported that `docker` was not recognised as a command.
- Docker image build and container execution could therefore not be tested in this environment.

### Local Uvicorn verification

Command:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
## Task 3 — Automated Release Gates

Implemented `mlops/pipeline_gates.py` with three release gates:

1. **Data quality:** checks missing values after pipeline imputation, expected raw and transformed feature counts, binary cancellation labels, constant features, and minimum minority-class share.
2. Model performance: requires ETA RMSE improvement of at least 30% over the training-mean baseline, cancellation PR-AUC of at least twice the positive-class share, and finite cancellation probabilities.
3. **Prediction outputs:** requires finite, positive ETA predictions and binary cancellation labels.

The minority-class floor defaults to 5% and is configurable using `--min-minority-share`. This is a practical, adjustable guardrail rather than a balanced-class requirement: cancellations are naturally less frequent than successful orders.

### Passing verification

Command:
`python mlops/pipeline_gates.py`

Results:
- Data quality: PASS; zero missing values after imputation; 19 raw features and 30 transformed features; no constant features; minority share 6.5426%.
- Model performance: PASS; ETA RMSE 6.1114 versus baseline 14.7496, a 58.57% improvement; cancellation PR-AUC 0.2553 versus minimum 0.1309; zero non-finite probabilities.
- Prediction outputs: PASS; 2,392/2,392 ETA predictions finite and positive; cancellation labels `[0, 1]`.
- Final result: `ALL RELEASE GATES PASSED`.

### Deliberate failure verification

Command:
`python mlops/pipeline_gates.py --self-test-failure`

The self-test injects a constant `items` feature into an in-memory feature copy. The data-quality gate correctly reported `Constant features: ['items']`; the model and output gates still ran and passed.

Final result: `RELEASE GATE FAILURE — DO NOT RELEASE`.

Exit code: `1` (verified).

The deliberate failure test did not modify the source CSV files or saved model artifacts.

## Task 4 — Structured Logging and Monitoring

### Structured prediction logging

- Prediction records are appended as JSON Lines to `logs/predictions.jsonl`.
- Each record includes a UTC timestamp, endpoint, model version, prediction, a `confidence` field (a derived score for cancellation predictions), latency in milliseconds, and error status.
- Raw request bodies, customer identifiers, personal data, and API keys are not logged.
- ETA confidence is null because the ETA model does not produce a calibrated uncertainty estimate.
- Cancellation derived score (certainty proxy) is calculated as `max(p, 1 - p)`. This is a score derived from the predicted probability, not a calibrated measure of predictive confidence.

### Monitoring metrics

A separate monitoring test sent 200 simulated prediction requests through FastAPI TestClient: 100 ETA requests and 100 cancellation-risk requests.

| Metric | Result |
|---|---:|
| Successful predictions | 200 |
| Errors | 0 |
| Cancellation flag share (last 100) | 21% |
| Latency observations | 200 |
| P50 latency | 9.375 ms |
| P95 latency | 13.779 ms |
| P99 latency | 14.170 ms |
| Maximum latency | 48.138 ms |

P99 latency is important because it measures the slowest 1% of requests and exposes tail-latency problems that an average can conceal.

### Verification

- API acceptance tests: PASS.
- Structured JSONL logging: PASS.
- Monitoring endpoint: PASS.
- 200 simulated prediction requests: PASS.
- Error count: 0.
- Twenty sample JSONL records are included below.

### Sample prediction logs

{"timestamp": "2026-12-15T12:19:59.750262+00:00", "endpoint": "/predict/eta", "model_version": "eta-v1", "prediction": 68.36255168390457, "confidence": null, "latency_ms": 9.634, "error": false}
{"timestamp": "2026-12-15T12:19:59.755108+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-risk-v1", "prediction": 0.051728884650076995, "confidence": 0.948271115349923, "latency_ms": 8.352, "error": false}
{"timestamp": "2026-12-15T12:19:59.777195+00:00", "endpoint": "/predict/eta", "model_version": "eta-v1", "prediction": 57.70289394458557, "confidence": null, "latency_ms": 11.065, "error": false}
{"timestamp": "2026-12-15T12:19:59.789613+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-risk-v1", "prediction": 0.16652905505706114, "confidence": 0.8334709449429388, "latency_ms": 10.981, "error": false}
{"timestamp": "2026-12-15T12:19:59.804342+00:00", "endpoint": "/predict/eta", "model_version": "eta-v1", "prediction": 62.49220953495772, "confidence": null, "latency_ms": 9.842, "error": false}
{"timestamp": "2026-12-15T12:19:59.819226+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-risk-v1", "prediction": 0.033644151764024806, "confidence": 0.9663558482359752, "latency_ms": 11.006, "error": false}
{"timestamp": "2026-12-15T12:19:59.831036+00:00", "endpoint": "/predict/eta", "model_version": "eta-v1", "prediction": 65.2715847506311, "confidence": null, "latency_ms": 9.688, "error": false}
{"timestamp": "2026-12-15T12:19:59.843018+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-risk-v1", "prediction": 0.3687024970918008, "confidence": 0.6312975029081992, "latency_ms": 9.029, "error": false}
{"timestamp": "2026-12-15T12:19:59.855045+00:00", "endpoint": "/predict/eta", "model_version": "eta-v1", "prediction": 57.84414862763671, "confidence": null, "latency_ms": 9.617, "error": false}
{"timestamp": "2026-12-15T12:19:59.867130+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-risk-v1", "prediction": 0.10959804536283592, "confidence": 0.8904019546371641, "latency_ms": 9.368, "error": false}
{"timestamp": "2026-12-15T12:19:59.880809+00:00", "endpoint": "/predict/eta", "model_version": "eta-v1", "prediction": 54.54762642059152, "confidence": null, "latency_ms": 10.784, "error": false}
{"timestamp": "2026-12-15T12:19:59.892449+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-risk-v1", "prediction": 0.061716923550735575, "confidence": 0.9382830764492645, "latency_ms": 9.144, "error": false}
{"timestamp": "2026-12-15T12:19:59.902896+00:00", "endpoint": "/predict/eta", "model_version": "eta-v1", "prediction": 30.46151591661729, "confidence": null, "latency_ms": 8.061, "error": false}
{"timestamp": "2026-12-15T12:19:59.906817+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-risk-v1", "prediction": 0.01993388543942286, "confidence": 0.9800661145605771, "latency_ms": 7.708, "error": false}
{"timestamp": "2026-12-15T12:19:59.921223+00:00", "endpoint": "/predict/eta", "model_version": "eta-v1", "prediction": 55.54849162440102, "confidence": null, "latency_ms": 7.623, "error": false}
{"timestamp": "2026-12-15T12:19:59.933087+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-risk-v1", "prediction": 0.08528449976644942, "confidence": 0.9147155002335505, "latency_ms": 7.667, "error": false}
{"timestamp": "2026-12-15T12:19:59.933087+00:00", "endpoint": "/predict/eta", "model_version": "eta-v1", "prediction": 39.652441967719916, "confidence": null, "latency_ms": 7.35, "error": false}
{"timestamp": "2026-12-15T12:19:59.948806+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-risk-v1", "prediction": 0.025688048769697953, "confidence": 0.974311951230302, "latency_ms": 7.697, "error": false}
{"timestamp": "2026-12-15T12:19:59.956093+00:00", "endpoint": "/predict/eta", "model_version": "eta-v1", "prediction": 52.23653911319371, "confidence": null, "latency_ms": 7.22, "error": false}
{"timestamp": "2026-12-15T12:19:59.972711+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-risk-v1", "prediction": 0.015578184349443228, "confidence": 0.9844218156505568, "latency_ms": 7.257, "error": false}

## Task 5 — Data Drift Monitoring

### Methodology

- Implemented in `mlops/drift.py`.
- Numeric drift is evaluated using the two-sample Kolmogorov–Smirnov (KS) test and Population Stability Index (PSI).
- Monitored numeric columns: `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, and `promo_used`.
- `prep_time_min` and `rider_load` are monitored as operational data-quality indicators, although they are excluded from the ETA model to prevent leakage.
- Numeric missing values are ignored in KS and numeric PSI calculations.
- Numeric PSI uses up to ten reference quantile bins. Duplicate quantile boundaries are removed. An epsilon of 1e-4 is added to empty bins.
- Weather PSI uses four categories: clear, rain, heavy_rain, and missing.
- Weather is categorical, so the KS test is not applied.
- PSI interpretation: below 0.10 indicates no drift; 0.10–0.20 indicates monitoring; above 0.20 indicates significant drift.

### Baseline comparison: Train vs Test
| Feature | Reference bins | KS statistic | KS p-value | PSI | Status |
|---|---:|---:|---:|---:|---|
| items | 6 | 0.0080 | 0.999620 | 0.0007 | No drift |
| order_value_inr | 10 | 0.0133 | 0.886114 | 0.0017 | No drift |
| distance_km | 10 | 0.0142 | 0.847073 | 0.0031 | No drift |
| prep_time_min (not a model feature) | 10 | 0.0144 | 0.832381 | 0.0030 | No drift |
| rider_load (not a model feature) | 5 | 0.0048 | 1.000000 | 0.0009 | No drift |
| promo_used | 1 | 0.0080 | 0.999620 | 0.0000 | No drift* |
| weather | 4 categories | N/A | N/A | 0.0007 | No drift |

All baseline PSI values are below 0.10. The unmodified test set shows no significant distribution drift relative to training data.

*`promo_used` collapses to one reference quantile bin because it is binary. Its PSI is zero by construction and cannot establish that its distribution is unchanged.*

### Controlled drift experiment

A separate in-memory copy of the test set was created:
- Added 4 km to every non-missing `distance_km` value.
- Randomly relabelled eligible weather observations, using seed 42, until exactly 598 of 2,392 rows (25%) were labelled `heavy_rain`.
- Missing weather observations were eligible for relabelling.
- Original `train.csv` and `test.csv` were not modified.

| Feature | Reference bins | KS statistic | KS p-value | PSI | Status |
|---|---:|---:|---:|---:|---|
| items | 6 | 0.0080 | 0.999620 | 0.0007 | No drift |
| order_value_inr | 10 | 0.0133 | 0.886114 | 0.0017 | No drift |
| distance_km | 10 | 0.6178 | <0.000001 | 9.5366 | Significant drift |
| prep_time_min (not a model feature) | 10 | 0.0144 | 0.832381 | 0.0030 | No drift |
| rider_load (not a model feature) | 5 | 0.0048 | 1.000000 | 0.0009 | No drift |
| promo_used | 1 | 0.0080 | 0.999620 | 0.0000 | No drift* |
| weather | 4 categories | N/A | N/A | 0.2326 | Significant drift |
The controlled experiment successfully detected both injected shifts: distance and weather. The remaining features retained their baseline distributions.

### Retraining rule

Investigate any feature with PSI above 0.10; PSI above 0.20 triggers a formal drift review and assessment of model performance on recent labelled data. Retrain only when the review confirms material performance degradation or a sustained change in the underlying data-generating process, followed by validation against the existing release gates.

### Verification

- Python syntax compilation: PASS.
- Train vs test drift analysis: PASS.
- Controlled distance shift detection: PASS.
- Controlled weather shift detection: PASS.
- Original source CSV files preserved: PASS.
