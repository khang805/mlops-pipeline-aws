"""
ML Inference API (FastAPI)
----------------------------
Serves the trained model via three endpoints:
  POST /predict  — Accept JSON features, return prediction + confidence.
  GET  /metrics  — Prometheus-format metrics.
  GET  /health   — Health check returning {"status": "ok"}.

Run locally:
    cd /path/to/project
    uvicorn serving.app:app --host 0.0.0.0 --port 8000
"""

import os
import sys
import glob
import time
import logging
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse, JSONResponse
from pydantic import BaseModel
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

# ── Add project root to path ────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from exporter.metrics import (
    model_accuracy,
    response_delay_seconds,
    records_processed_total,
    retrain_count_total,
    distribution_drift_detected,
    feature_added,
    feature_removed,
    datalake_unavailable,
)

# ── Logging ──────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("serving.app")

# ── Configuration ────────────────────────────────────────────────────
MODEL_DIR = os.getenv(
    "MODEL_DIR", os.path.join(os.path.dirname(__file__), "..", "model")
)

# ── FastAPI App ──────────────────────────────────────────────────────
app = FastAPI(
    title="MLOps Inference API",
    description="ML model serving with Prometheus metrics",
    version="1.0.0",
)


# ═════════════════════════════════════════════════════════════════════
# Model Loading
# ═════════════════════════════════════════════════════════════════════
def load_latest_model():
    """
    Find and load the latest model_v*.pkl file from MODEL_DIR.
    Returns the artifact dict containing model, scaler, and metadata.
    """
    pattern = os.path.join(MODEL_DIR, "model_v*.pkl")
    model_files = sorted(glob.glob(pattern))

    if not model_files:
        logger.error("No model files found in %s", MODEL_DIR)
        return None

    latest = model_files[-1]
    logger.info("Loading model from %s", latest)

    artifact = joblib.load(latest)

    # Update Prometheus accuracy gauge with loaded model's accuracy
    if "accuracy" in artifact:
        model_accuracy.set(artifact["accuracy"])

    logger.info(
        "Model loaded: v%s | accuracy=%.4f | algorithm=%s | features=%d",
        artifact.get("version", "?"),
        artifact.get("accuracy", 0),
        artifact.get("config_name", "?"),
        artifact.get("feature_count", 0),
    )
    return artifact


# Load model at startup
current_artifact = load_latest_model()


def get_model():
    """Get the current model artifact, reloading if necessary."""
    global current_artifact
    if current_artifact is None:
        current_artifact = load_latest_model()
    if current_artifact is None:
        raise HTTPException(status_code=503, detail="No model available")
    return current_artifact


# ═════════════════════════════════════════════════════════════════════
# Request / Response Schemas
# ═════════════════════════════════════════════════════════════════════
class PredictRequest(BaseModel):
    """Input schema for /predict endpoint."""
    features: list[float]


class PredictResponse(BaseModel):
    """Output schema for /predict endpoint."""
    prediction: int
    confidence: float
    model_version: int


# ═════════════════════════════════════════════════════════════════════
# Endpoints
# ═════════════════════════════════════════════════════════════════════

# ── POST /predict ────────────────────────────────────────────────────
@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """
    Accept JSON with feature values, return prediction and confidence.
    Measures latency with the response_delay_seconds histogram.
    """
    start_time = time.time()

    try:
        artifact = get_model()
        model = artifact["model"]
        scaler = artifact["scaler"]
        version = artifact.get("version", 0)
        expected_features = artifact.get("feature_count", 2)

        # Validate feature count
        if len(request.features) != expected_features:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Expected {expected_features} features, "
                    f"got {len(request.features)}"
                ),
            )

        # Prepare input: scale features using the saved scaler
        X = np.array(request.features).reshape(1, -1)
        X_scaled = scaler.transform(X)

        # Get prediction and probability
        prediction = int(model.predict(X_scaled)[0])
        probabilities = model.predict_proba(X_scaled)[0]
        confidence = float(max(probabilities))

        return PredictResponse(
            prediction=prediction,
            confidence=round(confidence, 4),
            model_version=version,
        )

    finally:
        # Record latency regardless of success/failure
        latency = time.time() - start_time
        response_delay_seconds.observe(latency)


# ── GET /metrics ─────────────────────────────────────────────────────
@app.get("/metrics")
async def metrics():
    """Return all Prometheus metrics in text format."""
    return PlainTextResponse(
        content=generate_latest().decode("utf-8"),
        media_type=CONTENT_TYPE_LATEST,
    )


# ── GET /health ──────────────────────────────────────────────────────
@app.get("/health")
async def health():
    """Health check endpoint — returns {"status": "ok"}."""
    return JSONResponse(content={"status": "ok"})


# ── GET / (root) ─────────────────────────────────────────────────────
@app.get("/")
async def root():
    """Root endpoint with API info."""
    artifact = current_artifact
    return {
        "service": "MLOps Inference API",
        "status": "running",
        "model_version": artifact.get("version", "none") if artifact else "none",
        "model_accuracy": artifact.get("accuracy", 0) if artifact else 0,
        "endpoints": ["/predict", "/metrics", "/health"],
    }


# ── Reload model endpoint (for redeployment) ────────────────────────
@app.post("/reload-model")
async def reload_model():
    """Reload the latest model from disk (called after retraining)."""
    global current_artifact
    current_artifact = load_latest_model()
    if current_artifact is None:
        raise HTTPException(status_code=503, detail="Failed to reload model")
    return {
        "status": "reloaded",
        "version": current_artifact.get("version"),
        "accuracy": current_artifact.get("accuracy"),
    }
