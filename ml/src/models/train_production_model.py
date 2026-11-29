
from pathlib import Path
import json

import joblib
import pandas as pd
import sklearn

from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = (
    PROJECT_ROOT
    / "ml"
    / "data"
    / "processed"
    / "andhra_pradesh_advanced_model_dataset.csv"
)

MODEL_DIR = PROJECT_ROOT / "ml" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "terrawatch_rainfall_risk.joblib"
METADATA_PATH = MODEL_DIR / "terrawatch_model_metadata.json"


# --------------------------------------------------
# 2. FEATURES
# --------------------------------------------------

FEATURES = [
    "rainfall_previous_day",
    "rainfall_previous_3_days",
    "rainfall_previous_7_days",
    "rainfall_previous_14_days",
    "rainfall_previous_30_days",
    "rainfall_max_previous_7_days",
    "rainy_days_previous_7_days",
    "temperature_previous_day",
    "temperature_previous_3_day_avg",
    "temperature_change_previous_day",
    "humidity_previous_day",
    "humidity_previous_3_day_avg",
    "humidity_change_previous_day",
    "wind_previous_day",
    "wind_max_previous_7_days",
    "month",
    "day_of_year",
]

TARGET = "target_heavy_rainfall"
DATE_COLUMN = "target_date"


# --------------------------------------------------
# 3. LOAD DATA
# --------------------------------------------------

print("\n========== TERRAWATCH PRODUCTION TRAINING ==========")

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

required_columns = FEATURES + [TARGET, DATE_COLUMN]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN])

df = df.sort_values(DATE_COLUMN).reset_index(drop=True)

if df[required_columns].isnull().any().any():
    raise ValueError("Missing values found in required columns.")

print(f"Total records: {len(df)}")
print(f"Locations: {df['location'].nunique()}")
print(f"Positive labels: {int(df[TARGET].sum())}")


# --------------------------------------------------
# 4. CHRONOLOGICAL TRAINING SPLITS
# --------------------------------------------------

train_mask = df[DATE_COLUMN] <= "2021-12-31"

calibration_mask = (
    (df[DATE_COLUMN] >= "2022-01-01")
    & (df[DATE_COLUMN] <= "2023-12-31")
)

train_df = df.loc[train_mask].copy()
calibration_df = df.loc[calibration_mask].copy()

if train_df.empty or calibration_df.empty:
    raise ValueError("Training or calibration dataset is empty.")

X_train = train_df[FEATURES]
y_train = train_df[TARGET].astype(int)

X_calibration = calibration_df[FEATURES]
y_calibration = calibration_df[TARGET].astype(int)

if y_train.nunique() != 2 or y_calibration.nunique() != 2:
    raise ValueError("Both splits must contain positive and negative labels.")

print("\n========== DATA SPLITS ==========")

print(
    f"Training: {len(train_df)} records | "
    f"{int(y_train.sum())} positives"
)

print(
    f"Calibration: {len(calibration_df)} records | "
    f"{int(y_calibration.sum())} positives"
)

print(
    f"Training dates: {train_df[DATE_COLUMN].min().date()} "
    f"to {train_df[DATE_COLUMN].max().date()}"
)

print(
    f"Calibration dates: {calibration_df[DATE_COLUMN].min().date()} "
    f"to {calibration_df[DATE_COLUMN].max().date()}"
)


# --------------------------------------------------
# 5. TRAIN BASE MODEL
# --------------------------------------------------

base_model = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                class_weight="balanced",
                max_iter=3000,
                random_state=42,
            ),
        ),
    ]
)

print("\n========== TRAINING BASE MODEL ==========")

base_model.fit(X_train, y_train)

print("Base model training completed.")


# --------------------------------------------------
# 6. CALIBRATE MODEL
# --------------------------------------------------

print("\n========== CALIBRATING MODEL ==========")

production_model = CalibratedClassifierCV(
    estimator=FrozenEstimator(base_model),
    method="sigmoid",
)

production_model.fit(X_calibration, y_calibration)

print("Sigmoid calibration completed.")


# --------------------------------------------------
# 7. SAVE MODEL
# --------------------------------------------------

joblib.dump(production_model, MODEL_PATH)

metadata = {
    "project": "TerraWatch",
    "model_name": "Calibrated Logistic Regression",
    "model_type": "binary rainfall risk classifier",
    "target": TARGET,
    "features": FEATURES,
    "number_of_features": len(FEATURES),
    "training_period": {
        "start": str(train_df[DATE_COLUMN].min().date()),
        "end": str(train_df[DATE_COLUMN].max().date()),
        "records": len(train_df),
        "positive_records": int(y_train.sum()),
    },
    "calibration_period": {
        "start": str(calibration_df[DATE_COLUMN].min().date()),
        "end": str(calibration_df[DATE_COLUMN].max().date()),
        "records": len(calibration_df),
        "positive_records": int(y_calibration.sum()),
        "method": "sigmoid",
    },
    "historical_evaluation_period": "2024-01-01 to 2025-12-31",
    "label_definition": "Next-day precipitation >= 64.5 mm",
    "location_count": int(df["location"].nunique()),
    "uses_location_as_feature": False,
    "operational_alert_threshold": None,
    "sklearn_version": sklearn.__version__,
}

with open(METADATA_PATH, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4)


# --------------------------------------------------
# 8. COMPLETION
# --------------------------------------------------

print("\n========== MODEL ARTIFACTS SAVED ==========")

print(f"Model: {MODEL_PATH}")
print(f"Metadata: {METADATA_PATH}")

print("\nProduction model preparation completed.")
print("No operational alert threshold has been assigned.")
