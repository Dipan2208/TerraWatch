
from pathlib import Path
import json

import joblib
import pandas as pd
import numpy as np


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = PROJECT_ROOT / "ml/models/terrawatch_rainfall_risk.joblib"

METADATA_PATH = PROJECT_ROOT / "ml/models/terrawatch_model_metadata.json"

DATA_PATH = (
    PROJECT_ROOT
    / "ml/data/processed/andhra_pradesh_advanced_model_dataset.csv"
)


# --------------------------------------------------
# 2. LOAD MODEL AND METADATA
# --------------------------------------------------

print("\n========== TERRAWATCH MODEL VALIDATION ==========")

if not MODEL_PATH.exists():
    raise FileNotFoundError("Production model not found.")

if not METADATA_PATH.exists():
    raise FileNotFoundError("Model metadata not found.")

model = joblib.load(MODEL_PATH)

with open(METADATA_PATH, "r", encoding="utf-8") as file:
    metadata = json.load(file)

features = metadata["features"]

print("Model loaded successfully.")
print(f"Model: {metadata['model_name']}")
print(f"Expected features: {len(features)}")


# --------------------------------------------------
# 3. LOAD SAMPLE INPUT
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

missing_features = [
    feature for feature in features
    if feature not in df.columns
]

if missing_features:
    raise ValueError(f"Missing input features: {missing_features}")

sample = df[features].head(5)

if sample.empty:
    raise ValueError("No sample records available.")

if sample.isnull().any().any():
    raise ValueError("Sample contains missing feature values.")


# --------------------------------------------------
# 4. GENERATE PREDICTIONS
# --------------------------------------------------

print("\n========== GENERATING SAMPLE PREDICTIONS ==========")

probabilities = model.predict_proba(sample)

if probabilities.shape != (len(sample), 2):
    raise ValueError("Unexpected prediction output shape.")

risk_scores = probabilities[:, 1]

if not np.isfinite(risk_scores).all():
    raise ValueError("Non-finite prediction scores detected.")

if not ((risk_scores >= 0) & (risk_scores <= 1)).all():
    raise ValueError("Prediction scores outside [0, 1].")


# --------------------------------------------------
# 5. DISPLAY RESULTS
# --------------------------------------------------

results = pd.DataFrame({
    "sample_number": range(1, len(sample) + 1),
    "calibrated_risk_score": risk_scores,
})

print(results.to_string(index=False))


# --------------------------------------------------
# 6. VALIDATION SUMMARY
# --------------------------------------------------

print("\n========== VALIDATION SUMMARY ==========")

print("Model loading: PASSED")
print("Feature validation: PASSED")
print("Prediction generation: PASSED")
print("Probability range: PASSED")
print("Finite output check: PASSED")

print("\nProduction model smoke test completed.")
print("Scores are not operational alert decisions.")
