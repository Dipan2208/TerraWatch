
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ==========================================
# 1. PROJECT PATHS
# ==========================================

project_root = Path(__file__).resolve().parents[3]

data_path = (
    project_root
    / "ml"
    / "data"
    / "processed"
    / "andhra_pradesh_advanced_model_dataset.csv"
)

output_dir = project_root / "ml" / "reports"
output_dir.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATA
# ==========================================

df = pd.read_csv(data_path)
df["target_date"] = pd.to_datetime(df["target_date"])

numeric_features = [
    "rainfall_previous_day",
    "rainfall_previous_3_days",
    "rainfall_previous_7_days",
    "temperature_previous_day",
    "temperature_previous_3_day_avg",
    "humidity_previous_day",
    "wind_previous_day",
    "month",
    "day_of_year",
]

categorical_features = ["location"]

X = df[numeric_features + categorical_features]
y = df["target_heavy_rainfall"].astype(int)

train_mask = df["target_date"] <= "2021-12-31"
validation_mask = (
    (df["target_date"] >= "2022-01-01")
    & (df["target_date"] <= "2023-12-31")
)

X_train = X.loc[train_mask]
y_train = y.loc[train_mask]

X_val = X.loc[validation_mask]
y_val = y.loc[validation_mask]


# ==========================================
# 3. BUILD MODEL
# ==========================================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features),
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=3000,
        random_state=42,
    )),
])


# ==========================================
# 4. TRAIN AND PREDICT
# ==========================================

print("Training Logistic Regression...")

model.fit(X_train, y_train)

probabilities = model.predict_proba(X_val)[:, 1]

print("\nValidation Average Precision:",
      round(average_precision_score(y_val, probabilities), 6))


# ==========================================
# 5. PROBABILITY BIN ANALYSIS
# ==========================================

results = pd.DataFrame({
    "actual": y_val.to_numpy(),
    "probability": probabilities,
})

results["probability_bin"] = pd.cut(
    results["probability"],
    bins=[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    include_lowest=True,
)

calibration = (
    results.groupby("probability_bin", observed=False)
    .agg(
        records=("actual", "size"),
        actual_heavy_rainfall=("actual", "sum"),
        observed_event_rate=("actual", "mean"),
        average_predicted_probability=("probability", "mean"),
    )
    .reset_index()
)

print("\n--- PROBABILITY BIN ANALYSIS ---")
print(calibration.to_string(index=False))

calibration.to_csv(
    output_dir / "probability_calibration_analysis.csv",
    index=False,
)


# ==========================================
# 6. FALSE-POSITIVE PROBABILITY SUMMARY
# ==========================================

false_positives = results[
    (results["actual"] == 0)
    & (results["probability"] >= 0.5)
]

print("\n--- FALSE POSITIVE SCORE SUMMARY ---")

if len(false_positives) > 0:
    print(false_positives["probability"].describe())
else:
    print("No false positives at threshold 0.5.")


# ==========================================
# 7. SAVE VALIDATION PREDICTIONS
# ==========================================

results.to_csv(
    output_dir / "probability_calibration_predictions.csv",
    index=False,
)

print("\nCalibration analysis completed.")
print("Reports saved in ml/reports/")
