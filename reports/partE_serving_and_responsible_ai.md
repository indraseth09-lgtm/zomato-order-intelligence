# Part E — Serving, MLOps and Responsible AI

## 1. Overview

This part implements and evaluates the serving and operational controls for the Zomato Order Intelligence Platform.

The system provides:
- Delivery-time estimation through a FastAPI endpoint.
- Cancellation-risk prediction through a FastAPI endpoint.
- A policy-grounded support assistant.
- Automated data-quality, model-performance and prediction-output release gates.
- Structured prediction logging and operational monitoring.
- Statistical data-drift detection.
- Model documentation, fairness evaluation, privacy controls and human-oversight policies.

The project uses synthetic data. Results demonstrate the implementation and evaluation of the system in this environment; they do not establish real-world production performance.

## 2. API serving

### 2.1 Application and model loading

The FastAPI application is implemented in `app/main.py`.

The application successfully loaded:
- ETA pipeline: `models/eta_pipeline.joblib`.
- Cancellation pipeline: `models/cancel_pipeline.joblib`.
- Cancellation decision threshold: `0.11`, loaded from `models/cancel_threshold.json`.
- Help-centre documents: 18.

The API exposes the following endpoints:

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Welcome response |
| `/health` | GET | Application health status |
| `/info` | GET | Model names, versions and features |
| `/predict/eta` | POST | Delivery-time prediction |
| `/predict/cancel-risk` | POST | Cancellation-risk probability and classification |
| `/support/ask` | POST | Policy-grounded support response |

The deployed model versions are `eta-v1` and `cancel-risk-v1`.

### 2.2 API validation and acceptance tests

The automated acceptance suite is implemented in `tests/api_checks.py`.

| Test | Expected result | Result |
|---|---|---|
| Welcome endpoint | HTTP 200 | PASS |
| Health endpoint | HTTP 200 | PASS |
| Model information endpoint | HTTP 200 | PASS |
| Valid ETA request | HTTP 200 | PASS |
| Valid cancellation-risk request | HTTP 200 | PASS |
| Normal support question | HTTP 200 | PASS |
| Prompt-injection attempt | Standard refusal | PASS |
| Invalid `items=0` | HTTP 422 | PASS |
| Invalid `weather="storm"` | HTTP 422 | PASS |
| Five-row ETA API/offline parity | Absolute tolerance 1e-9 | PASS |
| Five-row cancellation API/offline parity | Absolute tolerance 1e-9 | PASS |

The support assistant answered a normal missing-item refund question using retrieved policy sources. The observed retrieval similarity was 0.625433, above the configured threshold of 0.25.

The prompt-injection request was blocked by the input guard. The standard refusal was returned without sources, and retrieval and generation were not executed for that request.

Command:

```powershell
.\.venv\Scripts\python.exe tests\api_checks.py
```

Result:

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

A Hugging Face unauthenticated-request warning appeared during local support-model loading. The models loaded successfully. No Hugging Face API token was configured or stored.

## 3. Packaging and local serving

A root-level `Dockerfile` and `.dockerignore` were created.

The Dockerfile:
- Uses `python:3.12-slim`.
- Installs dependencies before copying application code.
- Uses the PyTorch CPU package index to avoid CUDA dependencies.
- Exposes port 8000.
- Starts the FastAPI application using Uvicorn.

The `.dockerignore` excludes virtual environments, Git files, notebooks, experiments, Chroma storage and logs. Runtime `data/` and `models/` directories remain in the Docker build context.

### Docker limitation

Docker availability was checked using:

```powershell
docker --version
```

Docker was unavailable because PowerShell did not recognise the command. Consequently, image building and container execution could not be verified in this environment. The Dockerfile is present, but a successful container build or deployment is not claimed.

### Local serving

The application was started using Uvicorn:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Local API acceptance and training-serving parity were verified separately through the automated API checks.

## 4. Automated release gates

The release-gate implementation is `mlops/pipeline_gates.py`.

Three gates are implemented.

### 4.1 Data-quality gate

Checks:
- Missing values after pipeline imputation.
- Expected raw and transformed feature counts.
- Binary cancellation target labels.
- Constant features.
- Minimum minority-class share.

The configurable minority-class floor defaults to 5%. This is an adjustable operational guardrail, not a requirement for balanced classes.

### 4.2 Model-performance gate

Checks:
- ETA RMSE improvement of at least 30% over the training-mean baseline.
- Cancellation PR-AUC of at least twice the positive-class share.
- Finite cancellation probabilities.

### 4.3 Prediction-output gate

Checks:
- ETA predictions are finite and positive.
- Cancellation predictions contain valid binary labels.

### Passing verification

Command:

```powershell
.\.venv\Scripts\python.exe mlops\pipeline_gates.py
```

| Check | Observed result | Status |
|---|---|---|
| Missing values after imputation | 0 | PASS |
| Raw feature count | 19 | PASS |
| Transformed feature count | 30 | PASS |
| Constant features | None | PASS |
| Training minority-class share | 6.5426% | PASS |
| ETA RMSE | 6.1114 | PASS |
| Training-mean baseline RMSE | 14.7496 | PASS |
| ETA RMSE improvement | 58.57% | PASS |
| Cancellation PR-AUC | 0.2553 | PASS |
| Minimum required cancellation PR-AUC | 0.1309 | PASS |
| Non-finite cancellation probabilities | 0 | PASS |
| Valid ETA outputs | 2,392 / 2,392 | PASS |
| Valid cancellation labels | 0 and 1 | PASS |

Final result:

```text
ALL RELEASE GATES PASSED
```

### 4.4 Deliberate failure verification

The release-gate self-test deliberately injects a constant `items` feature into an in-memory feature copy.

Command:

```powershell
.\.venv\Scripts\python.exe mlops\pipeline_gates.py --self-test-failure
```

The data-quality gate correctly identified:

```text
Constant features: ['items']
```

The model-performance and prediction-output gates continued to run and passed. The overall release decision was:

```text
RELEASE GATE FAILURE — DO NOT RELEASE
```

Exit code: `1`.

The deliberate failure test did not modify the original source CSV files or saved model artifacts.

## 5. Structured logging and monitoring

### 5.1 Prediction logging

Prediction records are appended as JSON Lines to:

`logs/predictions.jsonl`

Each record contains:
- UTC timestamp.
- Endpoint.
- Model version.
- Prediction.
- Confidence.
- Latency in milliseconds.
- Error status.

The logs exclude raw request bodies, customer identifiers, personal data and API keys.

ETA confidence is null because the ETA model does not produce a calibrated uncertainty estimate. Cancellation confidence is calculated as:

\[
\max(p,1-p)
\]

where \(p\) is the predicted cancellation probability. This is a confidence-style score, not a calibrated measure of predictive certainty.

### 5.2 Monitoring metrics

A separate monitoring test sent 200 simulated requests through FastAPI TestClient: 100 ETA requests and 100 cancellation-risk requests.

| Metric | Observed result |
|---|---:|
| Successful predictions | 200 |
| Errors | 0 |
| Cancellation flag share (last 100) | 21% |
| Latency observations | 200 |
| P50 latency | 9.375 ms |
| P95 latency | 13.779 ms |
| P99 latency | 14.170 ms |
| Maximum latency | 48.138 ms |

The monitoring implementation covers:
- Prediction volume and cancellation flag share.
- Error counts and prediction status.
- Request latency and percentile measurements.

P99 latency is particularly useful for monitoring tail latency because it captures the slowest 1% of requests rather than relying on average response time.

### 5.3 Verification

- API acceptance tests: PASS.
- Structured JSONL logging: PASS.
- Monitoring endpoint: PASS.
- 200 simulated prediction requests: PASS.
- Error count: 0.
- Twenty sample prediction records were inspected and contained no request bodies or direct identifiers.

The sample records are documented in `docs/verification_log.md`.

## 6. Data-drift monitoring

Drift monitoring is implemented in `mlops/drift.py`.

### 6.1 Methodology

Numeric drift is assessed using:
- Two-sample Kolmogorov–Smirnov (KS) statistic and p-value.
- Population Stability Index (PSI).

The six monitored numeric features are:

1. `items`
2. `order_value_inr`
3. `distance_km`
4. `prep_time_min`
5. `rider_load`
6. `promo_used`

`prep_time_min` and `rider_load` are monitored as operational data-quality indicators, although they are excluded from the prediction-time models to prevent leakage.

Numeric PSI uses up to ten reference quantile bins. Duplicate quantile boundaries are removed, and an epsilon of 1e-4 is added to empty bins. Missing numeric values are ignored in KS and numeric PSI calculations.

Weather is monitored using four categories: clear, rain, heavy_rain and missing. KS is not applied to this categorical feature.

PSI interpretation:

| PSI | Interpretation |
|---|---|
| Below 0.10 | No material drift indicated |
| 0.10–0.20 | Monitor |
| Above 0.20 | Significant drift; investigate |

### 6.2 Baseline comparison: training versus test

| Feature | Reference bins | KS statistic | KS p-value | PSI | Status |
|---|---:|---:|---:|---:|---|
| items | 6 | 0.0080 | 0.999620 | 0.0007 | No drift |
| order_value_inr | 10 | 0.0133 | 0.886114 | 0.0017 | No drift |
| distance_km | 10 | 0.0142 | 0.847073 | 0.0031 | No drift |
| prep_time_min | 10 | 0.0144 | 0.832381 | 0.0030 | No drift |
| rider_load | 5 | 0.0048 | 1.000000 | 0.0009 | No drift |
| promo_used | 1 | 0.0080 | 0.999620 | 0.0000 | Limited diagnostic value |
| weather | 4 categories | N/A | N/A | 0.0007 | No drift |

All baseline PSI values are below 0.10. The unmodified test set shows no significant distribution drift relative to training data under the implemented checks.

**Binary-feature limitation:** `promo_used` collapses to one reference quantile bin because it is binary. Its PSI is zero by construction and cannot establish that its distribution is unchanged.

### 6.3 Controlled drift experiment

A separate in-memory copy of the test set was used to test whether the monitoring implementation detects injected shifts.

Two changes were introduced:

- Added 4 km to every non-missing `distance_km` value.
- Randomly relabelled eligible weather observations, using seed 42, until exactly 598 of 2,392 rows (25%) were labelled `heavy_rain`. Missing weather observations were eligible for relabelling.

The original `train.csv` and `test.csv` files were not modified.

| Feature | Reference bins | KS statistic | KS p-value | PSI | Status |
|---|---:|---:|---:|---:|---|
| items | 6 | 0.0080 | 0.999620 | 0.0007 | No drift |
| order_value_inr | 10 | 0.0133 | 0.886114 | 0.0017 | No drift |
| distance_km | 10 | 0.6178 | <0.000001 | 9.5366 | Significant drift |
| prep_time_min | 10 | 0.0144 | 0.832381 | 0.0030 | No drift |
| rider_load | 5 | 0.0048 | 1.000000 | 0.0009 | No drift |
| promo_used | 1 | 0.0080 | 0.999620 | 0.0000 | Limited diagnostic value |
| weather | 4 categories | N/A | N/A | 0.2326 | Significant drift |

The experiment detected both injected changes:
- Distance: PSI 9.5366.
- Weather: PSI 0.2326.

The remaining monitored features retained their baseline distributions.

### 6.4 Retraining and investigation policy

- Investigate any feature with PSI above 0.10.
- PSI above 0.20 triggers a formal drift review.
- Assess model performance on recent labelled data before deciding whether retraining is necessary.
- Retrain only when the review confirms material performance deterioration or a sustained change in the underlying data-generating process.
- Validate any replacement model against the existing release gates.

Drift alone does not automatically trigger retraining.

## 7. Fairness evaluation — cancellation-risk model

### 7.1 Method

The saved cancellation pipeline was evaluated on the 2,392-row test set using the selected threshold of 0.11 from `models/cancel_threshold.json`.

The threshold was selected using five-fold out-of-fold training probabilities and the documented business cost function. It was not retuned using test-set results.

For each city, the following metrics were calculated:

- Selection rate: proportion of orders predicted as cancellation risks.
- True-positive rate (TPR): proportion of actual cancellations correctly flagged.
- False-positive rate (FPR): proportion of non-cancelled orders incorrectly flagged.
- Precision: proportion of flagged orders that were actually cancelled.

### 7.2 City-level results

| City | Test orders | Actual cancellations | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 0.1583 | 0.3636 | 0.1443 | 0.1463 |
| Delhi | 450 | 25 | 0.1311 | 0.5600 | 0.1059 | 0.2373 |
| Hyderabad | 426 | 29 | 0.1338 | 0.5172 | 0.1058 | 0.2632 |
| Mumbai | 525 | 29 | 0.2210 | 0.6897 | 0.1935 | 0.1724 |
| Pune | 473 | 41 | 0.1438 | 0.4634 | 0.1134 | 0.2794 |

### 7.3 Aggregate fairness measures

| Measure | Result |
|---|---:|
| Demographic parity difference | 0.0898 |
| Equal opportunity difference | 0.3260 |
| Selection ratio | 0.5934 |
| Selection ratio below 0.80 | Yes |

Demographic parity difference is the maximum minus minimum city selection rate. Equal opportunity difference is the maximum minus minimum city TPR. Selection ratio is the minimum city selection rate divided by the maximum city selection rate.

The selection ratio of 0.5934 is below the 0.80 screening threshold. The equal-opportunity difference of 0.3260 represents a 32.60 percentage-point gap between the highest and lowest city TPRs.

Mumbai has the highest selection rate and TPR. Bengaluru has the lowest TPR. Delhi has the lowest selection rate.

These differences warrant investigation. They do not, by themselves, establish discrimination or identify its cause.

Each city has only 25–41 actual cancellations. Consequently, city-level TPR and precision estimates are subject to sampling variability and should not be interpreted without considering their underlying sample sizes.

### 7.4 Mitigation and trade-off

Maintain a city-stratified fairness review covering selection rate, TPR, FPR and precision. Investigate data quality, operational differences and model performance before considering changes to the model or its operating threshold. Continue to require human review for consequential interventions.

The trade-off is additional monitoring and review workload. This approach avoids introducing city-specific thresholds without documented evidence that they improve fairness and performance without creating unacceptable business-cost consequences.

## 8. Privacy and data handling

The complete privacy inventory is maintained in `docs/decisions.md`, Section 2.

It classifies every column in the six generated CSV files and every key in the two generated JSON files.

Coverage:

| Generated source file | Fields or keys classified |
|---|---:|
| `orders.csv` | 16 |
| `customers.csv` | 6 |
| `restaurants.csv` | 5 |
| `interactions.csv` | 3 |
| `tickets.csv` | 3 |
| `anomaly_truth.csv` | 1 |
| `help_center.json` | 4 |
| `golden_set.json` | 4 |
| **Total** | **42** |

The inventory distinguishes direct identifiers, quasi-identifiers and non-identifying fields, with a decision and rationale for each field.

### 8.1 Prediction-log decision

The accepted policy is to exclude direct identifiers from routine prediction logs rather than pseudonymise them.

Logs do not store:
- Customer, user, order or ticket identifiers.
- Raw request bodies.
- Personal data.
- Free-text support messages.
- API keys.

Only operational information required for monitoring is retained, including timestamp, endpoint, model version, prediction, confidence, latency and error status.

### 8.2 Definitions

- **Pseudonymisation:** Replacing identifying information with artificial identifiers so that re-identification remains possible using separately held information.
- **Anonymisation:** Irreversibly transforming or removing identifying information so that an individual can no longer reasonably be identified.

The privacy inventory is based on the synthetic dataset schema. It does not establish that the same fields would be non-identifying in a real production environment. Free-text data must be treated cautiously because its contents can vary.

## 9. Model documentation and architecture decisions

The model cards are maintained separately:

- `docs/model_card_eta.md`
- `docs/model_card_cancel_risk.md`

They document intended use, training data, overall and segment-level performance, limitations, ethical considerations, monitoring and reproducibility.

Architecture decisions and the risk register are maintained in `docs/decisions.md`.

Four accepted architecture decision records cover:
1. Prediction-time feature availability and leakage prevention.
2. Cancellation threshold selection using business costs.
3. Exclusion of direct identifiers from prediction logs.
4. Human oversight for cancellation-risk interventions.

The risk register identifies eight risks and their controls, including ETA errors, cancellation false positives, city-level fairness differences, data drift, leakage, privacy exposure, staff overreliance and misuse of synthetic evaluation results.

## 10. Human-oversight policy

Cancellation-risk predictions are decision-support signals, not definitive outcomes.

The operating policy uses three risk bands:

| Risk band | Probability range | Required action | Expected orders per 1,000 |
|---|---|---|---:|
| Low | Below 0.11 | No proactive action; continue routine monitoring | 840 |
| Medium | 0.11 to below 0.20 | Send a proactive order-confirmation message | 106 |
| High | 0.20 or above | Refer the order to human support for review and appropriate customer contact | 54 |
| **Total** | | | **1,000** |

The counts are estimated from the test-set risk-band distribution and scaled to 1,000 orders.

### 10.1 Intervention cost

Let:
- \(C_m\) = cost of one confirmation message.
- \(C_c\) = cost of one human support call.

The intervention cost per 1,000 orders is:

\[
(106 \times C_m) + (54 \times C_c)
\]

The assignment does not specify monetary unit costs. Therefore, no unsupported monetary estimate is introduced.

The selected model threshold remains 0.11, derived from five-fold out-of-fold training probabilities using false-negative and false-positive costs of ₹120 and ₹15 respectively. The 0.20 boundary is an operational escalation threshold, not a separately optimised model threshold.

Human reviewers retain responsibility for consequential decisions. The model must not automatically cancel orders, deny service, issue or deny refunds, or impose penalties based solely on a risk score.

The expected band counts are workload estimates, not guaranteed future proportions.

## 11. Limitations and deployment considerations

- The project uses synthetic data; real-world model performance has not been established.
- Docker image building and container execution could not be tested because Docker was unavailable in the environment.
- Local API acceptance tests and training-serving parity checks passed.
- Cancellation precision remains limited at the selected operating threshold, and flagged orders require proportionate handling.
- City-level fairness differences warrant ongoing investigation.
- Drift checks identify distribution changes but do not, by themselves, prove that model performance has deteriorated.
- Binary `promo_used` PSI has limited diagnostic value because the reference distribution produces one quantile bin.
- Human oversight and privacy controls are required before any consequential real-world use.

## 12. Reproducibility and evidence

Key implementation files:

| Area | Implementation or evidence |
|---|---|
| FastAPI application | `app/main.py` |
| API acceptance checks | `tests/api_checks.py` |
| Docker packaging | `Dockerfile`, `.dockerignore` |
| Release gates | `mlops/pipeline_gates.py` |
| Prediction monitoring | `app/monitoring.py` |
| Drift monitoring | `mlops/drift.py` |
| ETA model card | `docs/model_card_eta.md` |
| Cancellation model card | `docs/model_card_cancel_risk.md` |
| Architecture decisions and privacy inventory | `docs/decisions.md` |
| Verification evidence | `docs/verification_log.md` |

The verification log records API acceptance, parity, validation, guardrail, release-gate, monitoring and drift results.

The implementation passed the recorded API acceptance checks, normal release gates, deliberate release-gate failure test, monitoring test and controlled drift experiment. Docker container execution remains unverified.

All results in this report relate to the synthetic capstone environment and should be interpreted within those limitations.