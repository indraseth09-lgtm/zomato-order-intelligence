# Capstone Project — Zomato Order Intelligence Platform

A synthetic order-intelligence platform covering data quality, delivery-time prediction, cancellation-risk prediction, customer intelligence, a support assistant, API deployment, and MLOps monitoring.

## 1. Project Overview

This project implements five components:

- **Part A — Data Quality and EDA:** data cleaning, duplicate removal, train/test splitting, outlier flagging, imputation, statistical testing, and exploratory analysis.
- **Part B — Predictive Modelling:** delivery-time regression, cancellation-risk classification, model evaluation, threshold selection, and a neural-network challenger.
- **Part C — Customer Intelligence:** customer segmentation, anomaly detection, and collaborative-filtering recommendations.
- **Part D — Support Assistant:** policy-document retrieval, hybrid search, reranking, ticket triage, answer generation, evaluation, and safety guardrails.
- **Part E — Deployment and MLOps:** FastAPI endpoints, API acceptance checks, prediction monitoring, data-drift detection, and release gates.

The datasets are synthetic and generated for this capstone exercise. The project does not represent a production Zomato system.

## 2. Repository Structure

```text
zomato-order-intelligence/
├── app/                  # FastAPI application and support-assistant modules
├── data/                 # Synthetic source data and processed datasets
├── docs/                 # Model cards, decisions, and verification log
├── experiments/          # Experiment tracking log
├── guardrails/            # Input and output safety checks
├── mlops/                 # Monitoring, drift detection, and release gates
├── models/                # Trained model artifacts and thresholds
├── prompts/               # Support, triage, and judge prompts
├── reports/               # Part A–D reports and evaluation outputs
├── scripts/               # Runnable Part A–E execution and evaluation scripts
├── src/                   # Data preparation, modelling, and customer intelligence
├── tests/                 # API and monitoring acceptance checks
├── Dockerfile
├── .dockerignore
├── .gitignore
├── .python-version
├── requirements.txt
└── README.md
```

The `chroma_store/` directory is generated locally when the Part D retrieval index is built. The `logs/` directory is used for runtime prediction logs. These are generated runtime directories and are not part of the tracked source files.

## 3. Data Sources and Data Dictionary

### 3.1 Primary source: `data/orders.csv`

The raw orders dataset contains 12,400 records, including 400 exact duplicate records.

| Column | Description |
|---|---|
| `order_id` | Unique order identifier |
| `customer_id` | Customer identifier |
| `restaurant_id` | Restaurant identifier |
| `order_ts` | Order timestamp |
| `city` | Order city |
| `items` | Number of items in the order |
| `order_value_inr` | Order value in Indian rupees |
| `distance_km` | Delivery distance in kilometres |
| `prep_time_min` | Food preparation time in minutes |
| `rider_load` | Rider workload indicator |
| `weather` | Weather condition |
| `payment_mode` | Payment method |
| `promo_used` | Promotion-used indicator |
| `delivery_time_min` | Delivery duration; ETA modelling target |
| `cancelled` | Cancellation outcome; cancellation-risk target |
| `refund_issued` | Refund-issued indicator |

### 3.2 Other source and supporting datasets

| File | Description |
|---|---|
| `customers.csv` | Customer attributes and behavioural aggregates. |
| `restaurants.csv` | Restaurant reference attributes. |
| `interactions.csv` | Customer–restaurant interaction and rating records. |
| `anomaly_truth.csv` | Ground-truth order IDs used for anomaly evaluation. |
| `tickets.csv` | Historical customer-support tickets. |
| `help_center.json` | Support knowledge-base content. |
| `golden_set.json` | Curated support-assistant evaluation questions and expected results. |
| `oos_questions.json` | Out-of-scope questions used for threshold evaluation. |
| `train.csv` | Cleaned training dataset before imputation. |
| `test.csv` | Cleaned test dataset before imputation. |
| `train_imputed.csv` | Training dataset after training-derived imputation. |
| `test_imputed.csv` | Test dataset after training-derived imputation. |
| `generate_data.py` | Deterministic synthetic data generator. |

The expected cleaned dataset contains 11,960 records after removal of the 400 exact duplicates.

**Data-generation caution:** The source datasets are included in the repository. Do not run the generator during routine reproduction because it rewrites the source datasets. Run it only when intentionally regenerating the deterministic synthetic source data.

## 4. Environment and Installation

### Requirements

- Python 3.12
- Windows PowerShell commands are shown below.
- Dependencies listed in `requirements.txt`.
- Local model assets for the Part D support assistant.

### Create and activate a virtual environment

From the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The project uses locally loaded Hugging Face models for the support assistant. The generator and embedding model are configured for local-only loading, so the required model assets must already be available in the local cache. The reranker may require model download if it is not cached.

No Hugging Face token or external API key is required by the configured local generator.

## 5. Reproducing the Project

Run commands from the repository root, in the order shown. The commands document the execution sequence for a new engineer or reviewer. Some steps generate or replace derived datasets, reports, model artifacts, or the local retrieval index.

### Part A — Data Quality and EDA

```powershell
$env:PYTHONPATH="."; .\.venv\Scripts\python.exe scripts\partA_pipeline.py
```

**Expected result:** cleans the raw orders, creates train/test datasets, flags outliers, performs training-derived imputation, and generates data-quality and EDA reports.

### Part B — Predictive Modelling

**ETA model**

```powershell
$env:PYTHONPATH="."; .\.venv\Scripts\python.exe scripts\partB_eta.py
```

**Expected result:** evaluates ETA model candidates, selects and fits the final ETA model, evaluates test performance, and saves the model and report outputs.

**Cancellation-risk model**

```powershell
$env:PYTHONPATH=".";.\.venv\Scripts\python.exe scripts\partB_cancel.py
```

**Expected result:** evaluates cancellation-risk candidates, performs out-of-fold threshold selection, evaluates the selected model, and saves the model, threshold, and report outputs.

**Neural-network challenger**

```powershell
$env:PYTHONPATH=".";.\.venv\Scripts\python.exe scripts\partB_neural.py
```

**Expected result:** trains and evaluates the neural-network challenger and records its comparison with the retained cancellation-risk model.

### Part C — Customer Intelligence

```powershell
$env:PYTHONPATH=".";.\.venv\Scripts\python.exe scripts\partC_customer_intelligence.py
```

**Expected result:** performs customer segmentation, anomaly detection, and collaborative-filtering analysis, and generates the Part C report.

### Part D — Support Assistant

Build the local retrieval index first:

```powershell
.\.venv\Scripts\python.exe scripts\partD_build_index.py
```

**Expected result:** builds and validates the persistent Chroma help-centre index in `chroma_store/`.

Run the retrieval and assistant evaluations:

```powershell
.\.venv\Scripts\python.exe scripts\partD_retrieval_eval.py
.\.venv\Scripts\python.exe scripts\partD_triage_eval.py
.\.venv\Scripts\python.exe scripts\partD_judge_eval.py
.\.venv\Scripts\python.exe scripts\partD_human_eval.py
.\.venv\Scripts\python.exe scripts\partD_input_guard_eval.py
.\.venv\Scripts\python.exe scripts\partD_output_guard_eval.py
.\.venv\Scripts\python.exe scripts\partD_threshold_eval.py
```

**Expected result:** evaluates retrieval quality, triage, answer quality, human-versus-judge agreement, input and output guardrails, and out-of-scope thresholds.

The judge evaluation must run before the human evaluation because the human evaluation consumes the judge results.

### Part E — API, Monitoring, Drift, and Release Gates

Run API acceptance checks:

```powershell
.\.venv\Scripts\python.exe tests\api_checks.py
```
**Expected result:** validates health and information endpoints, ETA and cancellation prediction parity, request validation, and support-assistant behaviour.

Run monitoring checks:

```powershell
.\.venv\Scripts\python.exe tests\monitoring_checks.py
```

**Expected result:** validates prediction logging and monitoring behaviour.

Run data-drift analysis:

```powershell
.\.venv\Scripts\python.exe mlops\drift.py
```

**Expected result:** compares training and test distributions, then evaluates controlled distance and weather shifts using drift statistics and PSI. Controlled shifts are applied to an in-memory test-data copy; the original train/test files remain unchanged.

Run release gates:

```powershell
$env:PYTHONPATH=".";.\.venv\Scripts\python.exe scripts\partE_release_gates.py
```

**Expected result:** validates data quality, model performance, and prediction-output requirements.

Run the intentional failure self-test:

```powershell
$env:PYTHONPATH="."; .\.venv\Scripts\python.exe scripts\partE_release_gates.py --self-test-failure
```

**Expected result:** injects a constant feature into an in-memory copy and verifies that the release gate detects the failure. The source datasets are not modified.

## 6. Running the API

Ensure the required model artifacts and Part D retrieval index are available.

From the repository root, start the local API:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The API is available at:

- Root: `http://127.0.0.1:8000/`
- Interactive API documentation: `http://127.0.0.1:8000/docs`
- Health: `http://127.0.0.1:8000/health`
- Model information: `http://127.0.0.1:8000/info`
- Monitoring snapshot: `http://127.0.0.1:8000/monitoring`

### Available endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API welcome and documentation link |
| GET | `/health` | Health check |
| GET | `/info` | Model versions, features, and threshold information |
| GET | `/monitoring` | Prediction-monitoring snapshot |
| POST | `/predict/eta` | Delivery-time prediction |
| POST | `/predict/cancel-risk` | Cancellation probability and risk flag |
| POST | `/support/ask` | Support-assistant response |

Stop the local server with `Ctrl+C`.

## 7. Model and Operational Notes

- ETA model: Lasso regression; saved as `models/eta_pipeline.joblib`.
- Cancellation-risk model: Logistic Regression; saved as `models/cancel_pipeline.joblib`.
- Cancellation decision threshold: loaded from `models/cancel_threshold.json`.
- Neural challenger: saved separately as `models/cancel_mlp.pt`.
- Support retrieval: Chroma vector store, dense embeddings, BM25 hybrid retrieval, and reranking.
- Support out-of-scope threshold: 0.25.
- Prediction logs are written to `logs/predictions.jsonl`.
- Drift analysis uses statistical tests and PSI.
- Release gates validate data, model, and prediction-output conditions.

Model decisions, limitations, and oversight considerations are documented under `docs/`. Detailed experimental and evaluation outputs are under `reports/`.

## 8. Docker Status

A `Dockerfile` and `.dockerignore` are included in the repository.

**Docker image build and container execution have not been tested because Docker was unavailable in the development environment.** The verified execution path is the local Python virtual environment and Uvicorn server described above.

## 9. Reproducibility and Data Integrity

- The project uses a fixed synthetic-data seed of 2026.
- Source datasets are retained in the repository.
- Data preparation and modelling transformations are implemented in the project code.
- Training-derived statistics are used for imputation and relevant feature engineering.
- Controlled drift and release-gate failure tests operate on in-memory data copies.
- Runtime-generated indexes and prediction logs are not treated as source datasets.
- No API keys or credentials are required for the verified local execution path.
