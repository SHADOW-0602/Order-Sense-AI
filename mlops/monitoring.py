#!/usr/bin/env python
"""MLOps monitoring: structured logging, counters, gauges, and latency tracking."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

LOG_DIR = Path(__file__).resolve().parents[1] / "logs"
PREDICTION_LOG = Path("logs/predictions.jsonl")

# Thread-safe metrics storage
_metrics_lock = threading.Lock()
_metrics = {
    "total_predictions": 0,
    "total_errors": 0,
    "cancel_flagged_count": 0,
    "last_100_cancel_flags": deque(maxlen=100),  # For gauge
    "latencies": deque(maxlen=10000),  # For latency distribution
}

# Latency percentiles cache
_latency_cache = {
    "p50": 0.0,
    "p95": 0.0,
    "p99": 0.0,
    "last_updated": 0.0,
}
_cache_lock = threading.Lock()
CACHE_TTL = 60  # seconds


def get_logger(name: str) -> logging.Logger:
    """Get a logger that writes JSON lines to the prediction log."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        handler = logging.FileHandler("logs/predictions.jsonl")
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)

    return logger


# Global prediction logger
_prediction_logger = get_logger("predictions")


def log_prediction(
    endpoint: str,
    model_version: str,
    prediction: Any,
    latency_ms: float,
    confidence: Optional[float] = None,
    extra: Dict[str, Any] = None,
) -> None:
    """
    Log a prediction to the JSONL file.

    Args:
        endpoint: API endpoint name (e.g., "predict/eta", "predict/cancel-risk", "support/ask")
        model_version: Version string of the model used
        prediction: The prediction value (will be JSON-serialized)
        latency_ms: Latency in milliseconds
        confidence: Optional confidence score (0-1)
        extra: Additional fields to include
    """
    # Update metrics
    with _metrics_lock:
        _metrics["total_predictions"] += 1
        _metrics["latencies"].append(latency_ms)

        # Update cancel flag gauge
        if endpoint == "predict/cancel-risk" and isinstance(prediction, dict):
            flag = prediction.get("flag", 0)
            _metrics["cancel_flagged_count"] += flag
            _metrics["last_100_cancel_flags"].append(flag)

        if extra and extra.get("error"):
            _metrics["total_errors"] += 1

    # Build log entry
    log_entry = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "model_version": model_version,
        "endpoint": endpoint,
        "prediction": prediction,
        "latency_ms": round(latency_ms, 2),
    }

    if confidence is not None:
        log_entry["confidence"] = confidence

    if extra:
        log_entry.update(extra)

    # Write to JSONL file
    logger = get_logger("predictions")
    logger.info(json.dumps(log_entry, ensure_ascii=False))


def get_metrics() -> Dict[str, Any]:
    """Get current metrics snapshot."""
    with _metrics_lock:
        total = _metrics["total_predictions"]
        flagged = _metrics["cancel_flagged_count"]
        last_100 = list(_metrics["last_100_cancel_flags"])
        recent_flag_rate = sum(last_100) / len(last_100) if last_100 else 0.0

        # Compute latency percentiles
        latencies = list(_metrics["latencies"])
        if latencies:
            sorted_lat = sorted(latencies)
            n = len(sorted_lat)
            p50 = sorted_lat[int(n * 0.50)]
            p95 = sorted_lat[int(n * 0.95)]
            p99 = sorted_lat[int(n * 0.99)]
        else:
            p50 = p95 = p99 = 0.0

        return {
            "total_predictions": _metrics["total_predictions"],
            "total_errors": _metrics["total_errors"],
            "cancel_flagged_count": _metrics["cancel_flagged_count"],
            "recent_cancel_flag_rate": round(recent_flag_rate, 4),
            "latency_p50_ms": round(p50, 2),
            "latency_p95_ms": round(p95, 2),
            "latency_p99_ms": round(p99, 2),
            "total_predictions_recorded": len(latencies),
        }


def get_latency_percentiles() -> Dict[str, float]:
    """Get cached latency percentiles (cached for CACHE_TTL seconds)."""
    global _latency_cache
    now = time.time()

    with _cache_lock:
        if now - _latency_cache["last_updated"] < 60:  # 60 second TTL
            return {
                "p50_ms": _latency_cache["p50"],
                "p95_ms": _latency_cache["p95"],
                "p99_ms": _latency_cache["p99"],
            }

        # Recompute
        with _metrics_lock:
            latencies = list(_metrics["latencies"])

        if latencies:
            sorted_lat = sorted(latencies)
            n = len(sorted_lat)
            p50 = sorted_lat[int(n * 0.50)]
            p95 = sorted_lat[int(n * 0.95)]
            p99 = sorted_lat[int(n * 0.99)]
        else:
            p50 = p95 = p99 = 0.0

        _latency_cache.update({
            "p50": round(p50, 2),
            "p95": round(p95, 2),
            "p99": round(p99, 2),
            "last_updated": now,
        })

        return {
            "p50_ms": _latency_cache["p50"],
            "p95_ms": _latency_cache["p95"],
            "p99_ms": _latency_cache["p99"],
        }


def reset_metrics() -> None:
    """Reset all metrics (for testing)."""
    global _metrics, _latency_cache
    with _metrics_lock:
        _metrics = {
            "total_predictions": 0,
            "total_errors": 0,
            "cancel_flagged_count": 0,
            "last_100_cancel_flags": deque(maxlen=100),
            "latencies": deque(maxlen=10000),
        }
    with _cache_lock:
        _latency_cache = {
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "last_updated": 0.0,
        }


class MetricsCollector:
    """Context manager for collecting metrics during a batch of predictions."""

    def __init__(self, endpoint: str, model_version: str):
        self.endpoint = endpoint
        self.model_version = model_version
        self.start_time = None

    def __enter__(self):
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        latency_ms = (time.perf_counter() - self.start_time) * 1000
        # Note: actual prediction logging should be done by the caller
        # This is just for latency tracking
        pass

    def log(self, prediction: Any, confidence: Optional[float] = None, extra: Dict = None):
        """Log the prediction with measured latency."""
        latency_ms = (time.perf_counter() - self.start_time) * 1000
        log_prediction(
            endpoint=self.endpoint,
            model_version=self.model_version,
            prediction=prediction,
            latency_ms=latency_ms,
            confidence=confidence,
            extra=extra,
        )


# Convenience functions for common endpoints
def log_eta_prediction(model_version: str, eta_minutes: float, latency_ms: float):
    log_prediction("predict/eta", model_version, {"eta_minutes": eta_minutes}, latency_ms)


def log_cancel_prediction(model_version: str, cancel_prob: float, flag: int, latency_ms: float):
    log_prediction(
        "predict/cancel-risk",
        model_version,
        {"cancel_probability": cancel_prob, "flag": flag},
        latency_ms,
        confidence=cancel_prob,
    )


def log_support_answer(
    model_version: str,
    answer: str,
    refused: bool,
    sources: List[str],
    latency_ms: float,
    guardrail_info: Dict = None,
):
    log_prediction(
        "support/ask",
        model_version,
        {
            "answer_length": len(answer),
            "refused": refused,
            "sources": sources,
        },
        latency_ms,
        extra={"guardrails": guardrail_info} if guardrail_info else None,
    )


if __name__ == "__main__":
    import sys
    import os

    # Simple test
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    # Reset and test
    reset_metrics()

    # Simulate some predictions
    for i in range(10):
        with MetricsCollector("predict/eta", "1.0.0") as mc:
            time.sleep(0.001)  # Simulate work
            mc.log({"eta_minutes": 45.2}, confidence=0.95)

    for i in range(5):
        with MetricsCollector("predict/cancel-risk", "1.0.0") as mc:
            time.sleep(0.001)
            mc.log({"cancel_probability": 0.1, "flag": 0}, confidence=0.1)

    # Test cancel flag gauge
    with MetricsCollector("predict/cancel-risk", "1.0.0") as mc:
        time.sleep(0.001)
        mc.log({"cancel_probability": 0.9, "flag": 1}, confidence=0.9)

    metrics = get_metrics()
    print("Metrics:", json.dumps(metrics, indent=2))

    latencies = get_latency_percentiles()
    print("Latencies:", json.dumps(latencies, indent=2))