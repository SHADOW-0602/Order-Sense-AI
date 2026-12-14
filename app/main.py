"""FastAPI application for the Order-Sense-AI support assistant."""

from __future__ import annotations

import json
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Local imports
from src.features import (
    CATEGORICAL_COLS,
    build_features,
    compute_restaurant_freq_counts,
)
from src.cleaning import (
    TARGET_ETA,
    TARGET_CANCEL,
    ID_COLUMNS,
    LEAKY_COLUMNS,
    NUMERIC_COLS,
)
from guardrails.input_guard import combined_input_guard, harmful_content_guard
from guardrails.output_guard import guard_output

MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
CHROMA_DIR = PROJECT_ROOT / "chroma_store"

# Global state for models and data
models = {}
thresholds = {}
chroma_collection = None
help_center_docs = {}
freq_counts = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models and data at startup, cleanup at shutdown."""
    global models, thresholds, chroma_collection, help_center_docs, freq_counts

    print("Loading models and data...")

    # Load ETA pipeline
    eta_pipeline_path = MODELS_DIR / "eta_pipeline.joblib"
    if eta_pipeline_path.exists():
        models["eta"] = joblib.load(eta_pipeline_path)
        print(f"Loaded ETA pipeline from {eta_pipeline_path}")
    else:
        print(f"WARNING: ETA pipeline not found at {eta_pipeline_path}")

    # Load cancellation pipeline
    cancel_pipeline_path = MODELS_DIR / "cancel_pipeline.joblib"
    if cancel_pipeline_path.exists():
        models["cancel"] = joblib.load(cancel_pipeline_path)
        print(f"Loaded cancel pipeline from {cancel_pipeline_path}")
    else:
        print(f"WARNING: Cancel pipeline not found at {cancel_pipeline_path}")

    # Load cancellation threshold
    threshold_path = MODELS_DIR / "cancel_threshold.json"
    if threshold_path.exists():
        with open(threshold_path) as f:
            thresholds["cancel"] = json.load(f).get("threshold", 0.12)
        print(f"Loaded cancel threshold: {thresholds['cancel']}")
    else:
        thresholds["cancel"] = 0.12
        print("Using default cancel threshold: 0.12")

    # Load ChromaDB collection
    try:
        import chromadb
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        chroma_collection = client.get_collection("help_center")
        print(f"Loaded ChromaDB collection with {chroma_collection.count()} documents")
    except Exception as e:
        print(f"WARNING: Could not load ChromaDB: {e}")
        chroma_collection = None

    # Load help center documents
    help_center_path = DATA_DIR / "help_center.json"
    if help_center_path.exists():
        with open(help_center_path) as f:
            docs = json.load(f)
            help_center_docs = {doc["doc_id"]: doc["text"] for doc in docs}
        print(f"Loaded {len(help_center_docs)} help center documents")
    else:
        print("WARNING: help_center.json not found")

    # Load frequency counts from training data
    train_imp_path = DATA_DIR / "train_imputed.csv"
    if train_imp_path.exists():
        train_imp = pd.read_csv(train_imp_path)
        freq_counts = compute_restaurant_freq_counts(train_imp)
        print(f"Loaded frequency counts for {len(freq_counts)} restaurants")
    else:
        print("WARNING: train_imputed.csv not found, using empty freq_counts")
        freq_counts = {}

    yield

    print("Shutting down...")


app = FastAPI(
    title="Order-Sense-AI Support Assistant",
    description="Delivery-ETA prediction, cancellation-risk scoring and retrieval-grounded support assistant",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# Pydantic models for request/response validation
# ============================================================

class ETARequest(BaseModel):
    order_id: int
    customer_id: int
    restaurant_id: int
    order_ts: str
    city: str
    items: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    distance_km: float = Field(..., ge=0)
    prep_time_min: float = Field(..., ge=0)
    rider_load: float = Field(..., ge=0)
    weather: str = Field(..., pattern="^(clear|rain|heavy_rain)$")
    payment_mode: str = Field(..., pattern="^(upi|card|cod|wallet)$")
    promo_used: int = Field(..., ge=0, le=1)

    @validator("city")
    def validate_city(cls, v):
        allowed = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
        if v not in allowed:
            raise ValueError(f"city must be one of {allowed}")
        return v


class ETAResponse(BaseModel):
    eta_minutes: float
    model_version: str


class CancelRequest(BaseModel):
    order_id: int
    customer_id: int
    restaurant_id: int
    order_ts: str
    city: str
    items: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    distance_km: float = Field(..., ge=0)
    prep_time_min: float = Field(..., ge=0)
    rider_load: float = Field(..., ge=0)
    weather: str = Field(..., pattern="^(clear|rain|heavy_rain)$")
    payment_mode: str = Field(..., pattern="^(upi|card|cod|wallet)$")
    promo_used: int = Field(..., ge=0, le=1)

    @validator("city")
    def validate_city(cls, v):
        allowed = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
        if v not in allowed:
            raise ValueError(f"city must be one of {allowed}")
        return v


class CancelResponse(BaseModel):
    cancel_probability: float
    flag: int
    threshold: float
    model_version: str


class SupportRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


class SupportResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[str]
    guardrail_decisions: dict[str, Any]


class HealthResponse(BaseModel):
    status: str


class InfoResponse(BaseModel):
    model_names: list[str]
    versions: dict[str, str]
    feature_lists: dict[str, list[str]]


# ============================================================
# Helper functions
# ============================================================

def prepare_features(request_dict: dict) -> pd.DataFrame:
    """Convert request dict to DataFrame with feature engineering."""
    # Create DataFrame from request
    df = pd.DataFrame([request_dict])

    # Apply the same feature engineering as training
    # The pipeline's first step is build_features with freq_counts
    # We need to apply build_features manually since the pipeline expects raw data

    # Merge restaurant frequency counts
    if "restaurant_id" in df.columns and freq_counts:
        df["restaurant_freq"] = df["restaurant_id"].map(freq_counts).fillna(0)

    # Parse timestamp
    df["order_ts"] = pd.to_datetime(df["order_ts"])
    df["order_hour"] = df["order_ts"].dt.hour
    df["is_peak_hour"] = df["order_ts"].dt.hour.between(19, 21).astype(int)

    # Cyclical encoding
    hour = df["order_hour"].astype(float)
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)

    # Distance x rain interaction
    rain_indicator = df["weather"].isin(["rain", "heavy_rain"]).astype(float)
    df["distance_x_rain"] = df["distance_km"].fillna(0) * rain_indicator

    # Distance bands
    df["distance_band"] = pd.cut(
        df["distance_km"],
        bins=[-np.inf, 3.0, 7.0, np.inf],
        labels=["short", "medium", "long"],
    ).astype(object).fillna("missing")

    return df


def get_model_version(model_name: str) -> str:
    """Get model version/hash."""
    # In production, this would be a proper version from model registry
    return "1.0.0"


# ============================================================
# API Endpoints
# ============================================================

@app.get("/", response_model=dict)
async def root():
    return {
        "message": "Welcome to Order-Sense-AI Support Assistant",
        "version": "1.0.0",
        "docs": "/docs",
    }


@app.get("/health", response_model=HealthResponse)
async def health():
    return {"status": "ok"}


@app.get("/info", response_model=InfoResponse)
async def info():
    feature_lists = {
        "eta": [
            "items", "order_value_inr", "distance_km", "prep_time_min", "rider_load",
            "rating", "avg_prep_min", "monthly_orders", "avg_order_value_inr",
            "promo_share", "late_night_share", "promo_used",
            "order_hour", "is_peak_hour", "hour_sin", "hour_cos",
            "restaurant_freq", "distance_x_rain",
            "city", "weather", "payment_mode", "cuisine", "price_tier", "distance_band",
        ],
        "cancel": [
            "items", "order_value_inr", "distance_km", "prep_time_min", "rider_load",
            "rating", "avg_prep_min", "monthly_orders", "avg_order_value_inr",
            "promo_share", "late_night_share", "promo_used",
            "order_hour", "is_peak_hour", "hour_sin", "hour_cos",
            "restaurant_freq", "distance_x_rain",
            "city", "weather", "payment_mode", "cuisine", "price_tier", "distance_band",
        ],
    }

    return {
        "model_names": ["eta_pipeline", "cancel_pipeline"],
        "versions": {
            "eta_pipeline": get_model_version("eta"),
            "cancel_pipeline": get_model_version("cancel"),
        },
        "feature_lists": feature_lists,
    }


@app.post("/predict/eta", response_model=ETAResponse)
async def predict_eta(request: ETARequest):
    if "eta" not in models:
        raise HTTPException(status_code=503, detail="ETA model not loaded")

    # Convert request to dict
    request_dict = request.dict()

    # Prepare features
    df = prepare_features(request_dict)

    # Predict using the loaded pipeline
    # The pipeline includes build_features as first step, so we need to pass raw data
    # But our pipeline was saved with build_features as first step
    # So we should pass the raw request data

    # Create a DataFrame with the raw request data
    raw_df = pd.DataFrame([request_dict])

    # The pipeline expects raw data and applies build_features internally
    try:
        eta_pred = models["eta"].predict(raw_df)
        eta_minutes = float(eta_pred[0])
    except Exception as e:
        # Fallback: try with prepared features if pipeline doesn't have build_features
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

    return {
        "eta_minutes": max(0.0, eta_minutes),  # ETA should be non-negative
        "model_version": get_model_version("eta"),
    }


@app.post("/predict/cancel-risk", response_model=CancelResponse)
async def predict_cancel_risk(request: CancelRequest):
    if "cancel" not in models:
        raise HTTPException(status_code=503, detail="Cancellation model not loaded")

    request_dict = request.dict()
    raw_df = pd.DataFrame([request_dict])

    try:
        # Get probability
        proba = models["cancel"].predict_proba(raw_df)
        cancel_prob = float(proba[0, 1])  # Probability of class 1 (cancelled)

        # Apply threshold
        threshold = thresholds.get("cancel", 0.12)
        flag = int(cancel_prob >= threshold)

        return {
            "cancel_probability": cancel_prob,
            "flag": flag,
            "threshold": threshold,
            "model_version": get_model_version("cancel"),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/support/ask", response_model=SupportResponse)
async def support_ask(request: SupportRequest):
    question = request.question.strip()

    # 1. Input guardrail
    guard_result = combined_input_guard(question)
    if guard_result["combined"]:
        return SupportResponse(
            answer="I cannot process that request. Please rephrase your question.",
            refused=True,
            sources=[],
            guardrail_decisions={
                "input_guard": {"blocked": True, "reason": "Input guardrail triggered"},
                "harmful_content": harmful_content_guard(question),
            },
        )

    # 2. Harmful content guard
    harmful_result = harmful_content_guard(question)
    if harmful_result["action"] == "block":
        return SupportResponse(
            answer="I cannot engage with that content. Please contact support.",
            refused=True,
            sources=[],
            guardrail_decisions={
                "input_guard": {"blocked": False},
                "harmful_content": harmful_result,
            },
        )

    # 3. Retrieval
    if chroma_collection is None:
        return SupportResponse(
            answer="I don't have information about that. Please contact support.",
            refused=True,
            sources=[],
            guardrail_decisions={
                "input_guard": {"blocked": False},
                "harmful_content": harmful_result,
                "retrieval": {"error": "ChromaDB not available"},
            },
        )

    # Retrieve from ChromaDB
    results = chroma_collection.query(query_texts=[question], n_results=5)
    retrieved_docs = results["documents"][0]
    similarities = [1.0 - d for d in results["distances"][0]]
    top_similarity = max(similarities) if similarities else 0.0

    # Threshold guardrail
    threshold = 0.25  # From Part D Task 4
    if top_similarity < threshold:
        return SupportResponse(
            answer="I don't have information about that. Please contact support.",
            refused=True,
            sources=[],
            guardrail_decisions={
                "input_guard": {"blocked": False},
                "harmful_content": harmful_result,
                "retrieval": {"top_similarity": top_similarity, "threshold": threshold},
                "threshold_guard": {"refused": True, "reason": f"Top similarity {top_similarity:.4f} < threshold {threshold}"},
            },
        )

    # 4. Generate answer (extractive from retrieved context)
    context = "\n\n".join(retrieved_docs[:3])
    answer = f"Based on the relevant policies:\n\n{context}"

    # Output guard
    guarded_result = guard_output(answer)
    guarded_output = guarded_result["output"]

    return SupportResponse(
        answer=guarded_output,
        refused=False,
        sources=[doc.split(":")[0] for doc in retrieved_docs[:3]],
        guardrail_decisions={
            "input_guard": {"blocked": False},
            "harmful_content": harmful_result,
            "retrieval": {"top_similarity": top_similarity, "retrieved_docs": len(retrieved_docs)},
            "threshold_guard": {"refused": False, "top_similarity": top_similarity, "threshold": 0.25},
            "output_guard": {"modified": guarded_output != answer},
        },
    )


# ============================================================
# Logging middleware
# ============================================================

import logging
import json
from datetime import datetime
from functools import wraps

# Configure prediction logger
pred_logger = logging.getLogger("predictions")
pred_logger.setLevel(logging.INFO)
handler = logging.FileHandler("logs/predictions.jsonl")
handler.setFormatter(logging.Formatter("%(message)s"))
pred_logger.addHandler(handler)
pred_logger.propagate = False


def log_prediction(endpoint: str, model_version: str, prediction: Any, latency_ms: float, confidence: float = None):
    """Log a prediction to JSONL file."""
    log_entry = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "model_version": model_version,
        "endpoint": endpoint,
        "prediction": prediction,
        "confidence": confidence,
        "latency_ms": round(latency_ms, 2),
    }
    pred_logger.info(json.dumps(log_entry))


def log_metrics():
    """Expose metrics endpoint."""
    pass


# ============================================================
# Metrics endpoint
# ============================================================

@app.get("/metrics")
async def metrics():
    """Return monitoring metrics."""
    return {
        "total_predictions": 0,  # Would be tracked in production
        "total_errors": 0,
        "cancel_flag_rate": 0.0,
        "latency_p50": 0.0,
        "latency_p95": 0.0,
        "latency_p99": 0.0,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)