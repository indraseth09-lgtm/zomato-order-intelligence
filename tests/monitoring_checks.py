
import sys
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from app.main import app
from tests.api_checks import REQUIRED_FIELDS, make_payload
from mlops.monitoring import monitor


def main():
    test_data = pd.read_csv(PROJECT_ROOT / "data" / "test.csv")
    eligible = test_data.dropna(subset=REQUIRED_FIELDS)

    assert len(eligible) >= 100

    sample = eligible.head(100).copy()

    print("Starting 200-request monitoring test...")

    with TestClient(app) as client:
        for _, row in sample.iterrows():
            payload = make_payload(row)

            eta_response = client.post(
                "/predict/eta", json=payload
            )
            assert eta_response.status_code == 200

            cancel_response = client.post(
                "/predict/cancel-risk", json=payload
            )
            assert cancel_response.status_code == 200

        metrics_response = client.get("/monitoring")
        assert metrics_response.status_code == 200

        metrics = metrics_response.json()

    assert metrics["total_predictions"] >= 200
    assert metrics["total_errors"] == 0
    assert metrics["latency_ms"]["count"] >= 200
    assert metrics["latency_ms"]["p50_ms"] is not None
    assert metrics["latency_ms"]["p95_ms"] is not None
    assert metrics["latency_ms"]["p99_ms"] is not None
    assert metrics["cancellation_observations"] >= 100

    print("\nMONITORING METRICS")
    print(metrics)
    print("\n200 simulated prediction requests: PASS")


if __name__ == "__main__":
    main()
