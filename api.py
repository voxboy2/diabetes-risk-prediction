
"""
FastAPI backend for NHANES Diabetes Risk Screening System.

Run:
    uvicorn api:app --reload --port 8000
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

BASE_DIR = os.path.dirname(__file__)
MODELS_DIR = os.path.join(BASE_DIR, "models")
DB_PATH = os.path.join(BASE_DIR, "database.db")

MODEL_FILES = {
    "random_forest": "random_forest_model.joblib",
    "xgboost": "xgboost_model.joblib",
    "logistic_regression": "logistic_regression_model.joblib",
}


def _path(name: str) -> str:
    return os.path.join(MODELS_DIR, name)


def load_artifacts() -> Dict[str, Any]:
    required = [
        "preprocessor.joblib",
        "raw_feature_names.joblib",
        "processed_feature_names.joblib",
        "feature_schema.joblib",
        "global_shap_importance.joblib",
    ] + list(MODEL_FILES.values())

    missing = [f for f in required if not os.path.exists(_path(f))]
    if missing:
        raise RuntimeError(
            "Missing model artefacts: "
            + ", ".join(missing)
            + ". Run: python train_nhanes_models.py"
        )

    artifacts = {
        "preprocessor": joblib.load(_path("preprocessor.joblib")),
        "raw_feature_names": joblib.load(_path("raw_feature_names.joblib")),
        "processed_feature_names": joblib.load(_path("processed_feature_names.joblib")),
        "feature_schema": joblib.load(_path("feature_schema.joblib")),
        "global_importance": joblib.load(_path("global_shap_importance.joblib")),
        "models": {name: joblib.load(_path(file)) for name, file in MODEL_FILES.items()},
    }

    metadata_path = _path("metadata.json")
    if os.path.exists(metadata_path):
        with open(metadata_path) as f:
            artifacts["metadata"] = json.load(f)
    else:
        artifacts["metadata"] = {}

    return artifacts


artifacts = load_artifacts()

app = FastAPI(title="NHANES Diabetes Risk Screening API")

conn = sqlite3.connect(DB_PATH, check_same_thread=False)
cursor = conn.cursor()
cursor.execute("""
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT,
    model TEXT,
    input_features TEXT,
    probability REAL,
    classification INTEGER,
    contributions TEXT
)
""")
conn.commit()


class PredictionRequest(BaseModel):
    model: str = "xgboost"
    features: Dict[str, Any]


def clean_input_features(features: Dict[str, Any]) -> pd.DataFrame:
    raw_names = artifacts["raw_feature_names"]
    row = {}
    schema = artifacts["feature_schema"]

    for name in raw_names:
        if name in features:
            value = features[name]
        else:
            value = schema.get(name, {}).get("default", np.nan)

        # Convert blank strings to NaN
        if value == "":
            value = np.nan

        row[name] = value

    return pd.DataFrame([row], columns=raw_names)


def explain_tree_model(model_name: str, processed: np.ndarray) -> Dict[str, float]:
    model = artifacts["models"][model_name]
    feature_names = artifacts["processed_feature_names"]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(processed)

    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    shap_values = np.asarray(shap_values)

    # Some SHAP versions return shape (n, features, classes)
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    return {
        feature: float(value)
        for feature, value in zip(feature_names, shap_values[0])
    }


def explain_linear_model(model_name: str, processed: np.ndarray) -> Dict[str, float]:
    # Lightweight explanation for logistic regression: coefficient * feature value.
    model = artifacts["models"][model_name]
    feature_names = artifacts["processed_feature_names"]
    values = processed[0]
    coefs = model.coef_[0]
    contrib = values * coefs
    return {feature: float(value) for feature, value in zip(feature_names, contrib)}


@app.get("/")
def root():
    return {
        "message": "NHANES Diabetes Risk Screening API is running",
        "models": list(artifacts["models"].keys()),
    }


@app.get("/schema")
def schema():
    return {
        "features": artifacts["feature_schema"],
        "raw_feature_names": artifacts["raw_feature_names"],
        "models": list(artifacts["models"].keys()),
        "metadata": artifacts.get("metadata", {}),
    }


@app.post("/predict")
def predict(request: PredictionRequest):
    model_name = request.model
    if model_name not in artifacts["models"]:
        raise HTTPException(status_code=400, detail=f"Unknown model: {model_name}")

    try:
        raw_df = clean_input_features(request.features)
        processed = artifacts["preprocessor"].transform(raw_df)
        model = artifacts["models"][model_name]
        probability = float(model.predict_proba(processed)[0, 1])
        classification = int(probability >= 0.5)

        if model_name in ["random_forest", "xgboost"]:
            contributions = explain_tree_model(model_name, processed)
        else:
            contributions = explain_linear_model(model_name, processed)

        cursor.execute(
            """
            INSERT INTO predictions
            (timestamp, model, input_features, probability, classification, contributions)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.utcnow().isoformat(),
                model_name,
                json.dumps(request.features),
                probability,
                classification,
                json.dumps(contributions),
            ),
        )
        conn.commit()

        return {
            "probability": probability,
            "classification": classification,
            "risk_label": "High risk" if classification == 1 else "Low risk",
            "contributions": contributions,
        }

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/feature-importance/{model_name}")
def feature_importance(model_name: str):
    if model_name not in artifacts["global_importance"]:
        raise HTTPException(status_code=400, detail="Global SHAP importance is available for random_forest and xgboost.")
    return {"importance": artifacts["global_importance"][model_name]}


@app.get("/predictions")
def predictions():
    rows = cursor.execute(
        """
        SELECT id, timestamp, model, input_features, probability, classification
        FROM predictions
        ORDER BY id DESC
        LIMIT 100
        """
    ).fetchall()

    return {
        "predictions": [
            {
                "id": row[0],
                "timestamp": row[1],
                "model": row[2],
                "input_features": json.loads(row[3]),
                "probability": row[4],
                "classification": row[5],
            }
            for row in rows
        ]
    }
