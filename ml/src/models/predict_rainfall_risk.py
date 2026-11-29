from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = (
    PROJECT_ROOT
    / "ml"
    / "models"
    / "terrawatch_rainfall_risk.joblib"
)

METADATA_PATH = (
    PROJECT_ROOT
    / "ml"
    / "models"
    / "terrawatch_model_metadata.json"
)


# --------------------------------------------------
# 2. LOAD MODEL
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_model():
    """Load the saved TerraWatch model and metadata."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_PATH}"
        )

    import json

    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    return model, metadata


# --------------------------------------------------
# 3. VALIDATE INPUT FEATURES
# --------------------------------------------------

def prepare_input(input_data, features):
    """Validate and arrange input weather features."""

    if not isinstance(input_data, dict):
        raise TypeError("Input must be a dictionary.")

    missing = [
        feature for feature in features
        if feature not in input_data
    ]

    extra = [
        feature for feature in input_data
        if feature not in features
    ]

    if missing:
        raise ValueError(
            f"Missing required features: {missing}"
        )

    if extra:
        raise ValueError(
            f"Unexpected features supplied: {extra}"
        )

    values = {}

    for feature in features:
        try:
            value = float(input_data[feature])
        except (TypeError, ValueError):
            raise ValueError(
                f"Feature '{feature}' must be numeric."
            )

        if not np.isfinite(value):
            raise ValueError(
                f"Feature '{feature}' must be finite."
            )

        values[feature] = value

    return pd.DataFrame([values], columns=features)


# --------------------------------------------------
# 4. SINGLE LOCATION PREDICTION
# --------------------------------------------------

def predict_risk(input_data):
    """
    Estimate next-day heavy-rainfall risk score.

    This function does not make operational alert decisions.
    """

    model, metadata = load_model()

    features = metadata["features"]

    X = prepare_input(input_data, features)

    probabilities = model.predict_proba(X)

    risk_score = float(probabilities[0, 1])

    return {
        "model": metadata["model_name"],
        "prediction_target": (
            "Next-day precipitation >= 64.5 mm"
        ),
        "risk_score": risk_score,
        "risk_score_percentage": round(
            risk_score * 100, 4
        ),
        "alert_decision": None,
        "message": (
            "Model risk score generated. "
            "No operational alert threshold is configured."
        ),
    }


# --------------------------------------------------
# 5. MULTIPLE LOCATION PREDICTIONS
# --------------------------------------------------

def predict_batch(input_records):
    """Generate predictions for multiple locations."""

    if not isinstance(input_records, list):
        raise TypeError("Input must be a list of dictionaries.")

    if not input_records:
        raise ValueError("Input list cannot be empty.")

    model, metadata = load_model()

    features = metadata["features"]

    validated_rows = [
        prepare_input(record, features).iloc[0].to_dict()
        for record in input_records
    ]

    X = pd.DataFrame(validated_rows, columns=features)

    probabilities = model.predict_proba(X)[:, 1]

    results = []

    for index, risk_score in enumerate(probabilities):
        results.append({
            "record_number": index + 1,
            "risk_score": float(risk_score),
            "risk_score_percentage": round(
                float(risk_score) * 100, 4
            ),
            "alert_decision": None,
        })

    return results
