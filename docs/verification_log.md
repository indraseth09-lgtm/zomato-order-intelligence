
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
