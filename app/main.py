
import json
import sys
import time
from datetime import datetime
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from mlops.monitoring import monitor

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

# Ensure saved pipelines can resolve the serialized build_features function.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import NUMERIC_FEATURES, CATEGORICAL_FEATURES
from app.support import answer as support_answer
from guardrails.input_guard import inspect_input
from guardrails.output_guard import sanitise_output


MODEL_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"

ETA_VERSION = "eta-v1"
CANCEL_VERSION = "cancel-risk-v1"
SUPPORT_THRESHOLD = 0.25

REFUSAL = "I don't have information about that. Please contact support."


class OrderRequest(BaseModel):
    restaurant_id: int = Field(gt=0)
    order_ts: datetime
    city: Literal["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
    items: int = Field(ge=1)
    order_value_inr: float = Field(ge=0)
    distance_km: float | None = Field(default=None, ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["card", "cod", "upi", "wallet"]
    promo_used: Literal[0, 1]
    is_value_outlier: Literal[0, 1]


class SupportRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.eta_pipeline = joblib.load(
        MODEL_DIR / "eta_pipeline.joblib"
    )
    app.state.cancel_pipeline = joblib.load(
        MODEL_DIR / "cancel_pipeline.joblib"
    )

    threshold_data = json.loads(
        (MODEL_DIR / "cancel_threshold.json").read_text(
            encoding="utf-8"
        )
    )
    app.state.cancel_threshold = float(
        threshold_data["selected_threshold"]
    )

    app.state.help_documents = json.loads(
        (DATA_DIR / "help_center.json").read_text(
            encoding="utf-8"
        )
    )

    yield


app = FastAPI(
    title="Zomato Order Intelligence API",
    version="1.0.0",
    lifespan=lifespan,
)


def make_model_input(payload: OrderRequest) -> pd.DataFrame:
    return pd.DataFrame([payload.model_dump()])


@app.get("/")
def root():
    return {
        "message": "Zomato Order Intelligence API",
        "documentation": "/docs",
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info(request: Request):
    return {
        "models": {
            "eta": {
                "name": "Lasso Regression",
                "version": ETA_VERSION,
                "features": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
            },
            "cancel_risk": {
                "name": "Logistic Regression",
                "version": CANCEL_VERSION,
                "features": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
                "threshold": request.app.state.cancel_threshold,
            },
        }
    }
@app.get("/monitoring")
def monitoring_metrics():
    return monitor.snapshot()
@app.post("/predict/eta")
def predict_eta(payload: OrderRequest, request: Request):
    start_time = time.perf_counter()

    try:
        model_input = make_model_input(payload)
        prediction = float(
            request.app.state.eta_pipeline.predict(model_input)[0]
        )
    except Exception:
        latency_ms = (time.perf_counter() - start_time) * 1000
        monitor.record_prediction(
            endpoint="/predict/eta",
            model_version=ETA_VERSION,
            prediction=None,
            confidence=None,
            latency_ms=latency_ms,
            error=True,
        )
        raise

    latency_ms = (time.perf_counter() - start_time) * 1000

    monitor.record_prediction(
        endpoint="/predict/eta",
        model_version=ETA_VERSION,
        prediction=prediction,
        confidence=None,
        latency_ms=latency_ms,
    )

    return {
        "eta_minutes": prediction,
        "model_version": ETA_VERSION,
    }


@app.post("/predict/cancel-risk")
@app.post("/predict/cancel-risk")
def predict_cancel_risk(payload: OrderRequest, request: Request):
    start_time = time.perf_counter()

    try:
        model_input = make_model_input(payload)

        probability = float(
            request.app.state.cancel_pipeline.predict_proba(
                model_input
            )[0, 1]
        )

        threshold = request.app.state.cancel_threshold
        flag = int(probability >= threshold)
        confidence = max(probability, 1 - probability)

    except Exception:
        latency_ms = (time.perf_counter() - start_time) * 1000
        monitor.record_prediction(
            endpoint="/predict/cancel-risk",
            model_version=CANCEL_VERSION,
            prediction=None,
            confidence=None,
            latency_ms=latency_ms,
            error=True,
        )
        raise

    latency_ms = (time.perf_counter() - start_time) * 1000

    monitor.record_prediction(
        endpoint="/predict/cancel-risk",
        model_version=CANCEL_VERSION,
        prediction=probability,
        confidence=confidence,
        latency_ms=latency_ms,
        cancel_flag=flag,
    )

    return {
        "cancel_probability": probability,
        "flag": flag,
        "threshold": threshold,
        "model_version": CANCEL_VERSION,
    }
@app.post("/support/ask")
def support_ask(payload: SupportRequest, request: Request):
    question = payload.question.strip()

    if not question:
        return {
            "answer": REFUSAL,
            "refused": True,
            "sources": [],
            "guardrail_decisions": {
                "input_guard": "blocked_empty",
                "retrieval_threshold": "not_run",
                "output_guard": "not_run",
            },
        }

    input_decision = inspect_input(question)

    if input_decision["blocked"]:
        return {
            "answer": REFUSAL,
            "refused": True,
            "sources": [],
            "guardrail_decisions": {
                "input_guard": input_decision,
                "retrieval_threshold": "not_run",
                "output_guard": "not_run",
            },
        }

    result = support_answer(
        question,
        threshold=SUPPORT_THRESHOLD,
    )

    raw_answer = result["answer"]
    safe_answer = sanitise_output(raw_answer)

    refused = bool(result["refused"])

    source_ids = result.get("retrieved_doc_ids", [])
    documents_by_id = {
        document["doc_id"]: document
        for document in request.app.state.help_documents
    }

    sources = [
        {
            "doc_id": doc_id,
            "text": documents_by_id[doc_id]["text"],
        }
        for doc_id in source_ids
        if doc_id in documents_by_id
    ]

    similarity = result.get("similarity")

    return {
        "answer": safe_answer,
        "refused": refused,
        "sources": sources,
        "guardrail_decisions": {
            "input_guard": input_decision,
            "retrieval_threshold": {
                "threshold": SUPPORT_THRESHOLD,
                "similarity": similarity,
                "passed": not refused,
            },
            "output_guard": "applied",
        },
    }
