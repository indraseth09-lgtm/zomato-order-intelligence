
import json
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = PROJECT_ROOT / "logs"
LOG_FILE = LOG_DIR / "predictions.jsonl"


class PredictionMonitor:
    def __init__(self):
        self.lock = threading.Lock()
        self.total_predictions = 0
        self.total_errors = 0
        self.cancellation_flags = deque(maxlen=100)
        self.latencies = deque(maxlen=1000)

        LOG_DIR.mkdir(parents=True, exist_ok=True)

    def record_prediction(
        self,
        endpoint,
        model_version,
        prediction,
        confidence,
        latency_ms,
        error=False,
        cancel_flag=None,
    ):
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "endpoint": endpoint,
            "model_version": model_version,
            "prediction": prediction,
            "confidence": confidence,
            "latency_ms": round(float(latency_ms), 3),
            "error": bool(error),
        }

        with self.lock:
            if error:
                self.total_errors += 1
            else:
                self.total_predictions += 1
                self.latencies.append(float(latency_ms))

                if cancel_flag is not None:
                    self.cancellation_flags.append(int(cancel_flag))

            with LOG_FILE.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record) + "\n")

    def snapshot(self):
        with self.lock:
            latency_values = list(self.latencies)

            if latency_values:
                percentiles = np.percentile(
                    latency_values, [50, 95, 99]
                )
                latency_summary = {
                    "count": len(latency_values),
                    "p50_ms": round(float(percentiles[0]), 3),
                    "p95_ms": round(float(percentiles[1]), 3),
                    "p99_ms": round(float(percentiles[2]), 3),
                    "max_ms": round(float(max(latency_values)), 3),
                }
            else:
                latency_summary = {
                    "count": 0,
                    "p50_ms": None,
                    "p95_ms": None,
                    "p99_ms": None,
                    "max_ms": None,
                }

            cancellation_share = (
                sum(self.cancellation_flags)
                / len(self.cancellation_flags)
                if self.cancellation_flags
                else None
            )

            return {
                "total_predictions": self.total_predictions,
                "total_errors": self.total_errors,
                "cancellation_flag_share_last_100": (
                    round(cancellation_share, 4)
                    if cancellation_share is not None
                    else None
                ),
                "cancellation_observations": len(
                    self.cancellation_flags
                ),
                "latency_ms": latency_summary,
            }


monitor = PredictionMonitor()
