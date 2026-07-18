"""
2_backend/main.py
──────────────────────────────────────────────────────────────
FastAPI server that:
  1. Loads the pre-trained master_model.h5 from Colab
  2. Exposes a /predict endpoint for the React frontend
  3. Serves training history metrics for the dashboard
  4. Streams live prediction confidence via WebSocket (optional demo)

Run:
    cd 2_backend
    uvicorn main:app --reload --port 8000
"""

import os
import json
import time
import numpy as np
from pathlib import Path
from typing import List, Optional

import tensorflow as tf
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ─────────────────────────────────────────────────────────────
# App initialisation
# ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="Federated Learning — Fraud Detection API",
    description="Serves a master model trained via Federated Averaging across 5 simulated bank clients.",
    version="1.0.0"
)

# Allow React dev server (port 3000) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────────────────────
# Model & history loading
# ─────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
MODEL_PATH  = BASE_DIR / "models" / "master_model.h5"
HISTORY_PATH = BASE_DIR / "models" / "training_history.json"

print(f"[Server] Loading model from: {MODEL_PATH}")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"\n\n❌ master_model.h5 not found at {MODEL_PATH}\n"
        "   Please complete Phase 1 (Google Colab) first and download the model.\n"
        "   See 1_ml_pipeline/README.md for instructions.\n"
    )

model = tf.keras.models.load_model(str(MODEL_PATH))
print(f"[Server] ✅ Model loaded. Input shape: {model.input_shape}")

# Load training history if available
training_history = []
if HISTORY_PATH.exists():
    with open(HISTORY_PATH, "r") as f:
        training_history = json.load(f)
    print(f"[Server] ✅ Training history loaded ({len(training_history)} rounds)")

# ─────────────────────────────────────────────────────────────
# Feature engineering (mirrors data_partitioner.py preprocessing)
# ─────────────────────────────────────────────────────────────

# These stats come from the original dataset and are used to
# normalise the 'amount' field sent from the frontend.
# If you retrained on different data, update these constants.
AMOUNT_MEAN = 88.35  # Mean transaction amount from creditcard.csv
AMOUNT_STD  = 250.12 # Std dev of transaction amount

def preprocess_input(features: List[float]) -> np.ndarray:
    """
    Expects a flat list of 29 floats:
      [V1, V2, ..., V28, Amount_normalised]
    Normalises the Amount field and returns a (1, 29) numpy array.
    """
    arr = np.array(features, dtype=np.float32)

    if len(arr) != 29:
        raise ValueError(f"Expected 29 features, got {len(arr)}")

    # Normalise the last element (Amount) if it looks like raw currency
    # The frontend sends raw amount; we normalise server-side
    arr[-1] = (arr[-1] - AMOUNT_MEAN) / AMOUNT_STD

    return arr.reshape(1, -1)

# ─────────────────────────────────────────────────────────────
# Request / Response schemas
# ─────────────────────────────────────────────────────────────

class TransactionRequest(BaseModel):
    """
    A single credit card transaction.
    V1–V28 are PCA-anonymised features from the Kaggle dataset.
    amount is the raw transaction amount in USD.
    """
    V1:  float = Field(default=0.0)
    V2:  float = Field(default=0.0)
    V3:  float = Field(default=0.0)
    V4:  float = Field(default=0.0)
    V5:  float = Field(default=0.0)
    V6:  float = Field(default=0.0)
    V7:  float = Field(default=0.0)
    V8:  float = Field(default=0.0)
    V9:  float = Field(default=0.0)
    V10: float = Field(default=0.0)
    V11: float = Field(default=0.0)
    V12: float = Field(default=0.0)
    V13: float = Field(default=0.0)
    V14: float = Field(default=0.0)
    V15: float = Field(default=0.0)
    V16: float = Field(default=0.0)
    V17: float = Field(default=0.0)
    V18: float = Field(default=0.0)
    V19: float = Field(default=0.0)
    V20: float = Field(default=0.0)
    V21: float = Field(default=0.0)
    V22: float = Field(default=0.0)
    V23: float = Field(default=0.0)
    V24: float = Field(default=0.0)
    V25: float = Field(default=0.0)
    V26: float = Field(default=0.0)
    V27: float = Field(default=0.0)
    V28: float = Field(default=0.0)
    amount: float = Field(default=50.0, ge=0.0, description="Raw transaction amount in USD")


class PredictionResponse(BaseModel):
    fraud_probability: float
    is_fraud:          bool
    confidence_label:  str   # "LOW RISK" | "MEDIUM RISK" | "HIGH RISK" | "CRITICAL"
    processing_ms:     float


class HealthResponse(BaseModel):
    status:        str
    model_loaded:  bool
    fl_rounds:     int
    best_auc:      Optional[float]
    tf_version:    str

# ─────────────────────────────────────────────────────────────
# Helper
# ─────────────────────────────────────────────────────────────

def classify_risk(prob: float) -> str:
    if prob < 0.25:   return "LOW RISK"
    if prob < 0.50:   return "MEDIUM RISK"
    if prob < 0.80:   return "HIGH RISK"
    return "CRITICAL"

def transaction_to_features(t: TransactionRequest) -> List[float]:
    return [
        t.V1,  t.V2,  t.V3,  t.V4,  t.V5,
        t.V6,  t.V7,  t.V8,  t.V9,  t.V10,
        t.V11, t.V12, t.V13, t.V14, t.V15,
        t.V16, t.V17, t.V18, t.V19, t.V20,
        t.V21, t.V22, t.V23, t.V24, t.V25,
        t.V26, t.V27, t.V28, t.amount
    ]

# ─────────────────────────────────────────────────────────────
# API Routes
# ─────────────────────────────────────────────────────────────

@app.get("/", tags=["Root"])
def root():
    return {
        "message": "Federated Learning Fraud Detection API",
        "docs":    "http://localhost:8000/docs"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check():
    best_auc = None
    if training_history:
        best_auc = max(r.get("auc", 0) for r in training_history)

    return HealthResponse(
        status       = "ok",
        model_loaded = True,
        fl_rounds    = len(training_history),
        best_auc     = best_auc,
        tf_version   = tf.__version__
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict(transaction: TransactionRequest):
    """
    Accepts a transaction and returns a fraud probability (0–1).

    The model was trained via **Federated Learning** across 5 simulated
    bank clients — raw transaction data never left each client.
    """
    t0 = time.perf_counter()

    try:
        features = transaction_to_features(transaction)
        X        = preprocess_input(features)
        prob     = float(model.predict(X, verbose=0)[0][0])
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

    elapsed_ms = (time.perf_counter() - t0) * 1000

    return PredictionResponse(
        fraud_probability = round(prob, 6),
        is_fraud          = prob >= 0.5,
        confidence_label  = classify_risk(prob),
        processing_ms     = round(elapsed_ms, 2)
    )


@app.get("/training-history", tags=["Metrics"])
def get_training_history():
    """
    Returns the FL training history (AUC, F1, Precision, Recall per round).
    Consumed by the React dashboard to render the accuracy chart.
    """
    if not training_history:
        return {"rounds": [], "message": "No training history found. Place training_history.json in models/"}
    return {"rounds": training_history}


@app.get("/model-info", tags=["Metrics"])
def model_info():
    """Returns basic metadata about the loaded model."""
    return {
        "architecture":  "Sequential — Dense(128) → Dense(64) → Dense(32) → Dense(16) → Sigmoid",
        "input_features": 29,
        "output":         "Fraud probability (0–1)",
        "training_type":  "Federated Averaging (FedAvg)",
        "num_clients":    5,
        "fl_rounds":      len(training_history),
        "dataset":        "Kaggle Credit Card Fraud Detection",
        "note":           "Raw transaction data never left client nodes during training"
    }


# ─────────────────────────────────────────────────────────────
# Optional: WebSocket for live demo streaming
# ─────────────────────────────────────────────────────────────

@app.websocket("/ws/live-demo")
async def live_demo(websocket: WebSocket):
    """
    Streams simulated live transactions to the frontend for the demo mode.
    The frontend can call this to animate the dashboard with fake traffic.
    """
    await websocket.accept()
    rng = np.random.default_rng()

    try:
        while True:
            # Generate a random transaction (mostly normal, occasionally fraudulent)
            is_fraud_sim = rng.random() < 0.02   # 2% fraud rate
            features     = rng.normal(0, 1, 28).tolist()
            amount       = rng.exponential(50) if not is_fraud_sim else rng.uniform(200, 2000)

            X    = preprocess_input(features + [amount])
            prob = float(model.predict(X, verbose=0)[0][0])

            await websocket.send_json({
                "fraud_probability": round(prob, 4),
                "is_fraud":          prob >= 0.5,
                "confidence_label":  classify_risk(prob),
                "amount":            round(amount, 2),
                "timestamp":         time.time()
            })

            await __import__("asyncio").sleep(1.5)   # send one event per 1.5s

    except WebSocketDisconnect:
        print("[WS] Client disconnected from live demo stream")
