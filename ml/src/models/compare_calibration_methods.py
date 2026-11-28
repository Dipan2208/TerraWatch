
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ==========================================
# 1. PATHS AND DATA
# ==========================================

ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = (
    ROOT / "ml" / "data" / "processed"
    / "andhra_pradesh_advanced_model_dataset.csv"
)

REPORT_DIR = ROOT / "ml" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)
df["target_date"] = pd.to_datetime(df["target_date"])


# ==========================================
# 2. FEATURES AND TEMPORAL SPLIT
# ==========================================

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

feature_columns = numeric_features + categorical_features

X = df[feature_columns]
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
# 3. PREPROCESSING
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


# ==========================================
# 4. BASE MODELS
# ==========================================

def build_model(class_weight):
    return Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("classifier", LogisticRegression(
            class_weight=class_weight,
            max_iter=3000,
            random_state=42,
        )),
    ])


# ==========================================
# 5. FIT MODELS
# ==========================================

models = {
    "Balanced Logistic": build_model("balanced"),
    "Unweighted Logistic": build_model(None),
}

predictions = {}

print("\nTraining base models...")

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions[name] = model.predict_proba(X_val)[:, 1]



# ==========================================
# 6. CALIBRATION EXPERIMENT
# ==========================================

# Exploratory only:
# The validation labels are used to fit the calibrator
# and evaluate it. These scores are optimistic and are
# NOT unbiased estimates of future performance.

balanced_model = models["Balanced Logistic"]

for method in ["sigmoid", "isotonic"]:
    print(f"\nFitting {method} calibration...")

    calibrated_model = CalibratedClassifierCV(
        estimator=FrozenEstimator(balanced_model),
        method=method,
    )

    calibrated_model.fit(X_val, y_val)

    predictions[f"Balanced + {method}"] = (
        calibrated_model.predict_proba(X_val)[:, 1]
    )


# ==========================================
# 7. EVALUATION
# ==========================================

rows = []

for name, probability in predictions.items():

    predicted_class = (probability >= 0.5).astype(int)

    rows.append({
        "model": name,
        "average_precision": average_precision_score(
            y_val, probability
        ),
        "roc_auc": roc_auc_score(y_val, probability),
        "brier_score": brier_score_loss(y_val, probability),
        "predicted_positive_at_0_5": int(predicted_class.sum()),
        "actual_positive": int(y_val.sum()),
        "mean_predicted_probability": float(probability.mean()),
    })


results = pd.DataFrame(rows)

print("\n--- CALIBRATION COMPARISON ---")
print(results.to_string(index=False))

results.to_csv(
    REPORT_DIR / "calibration_method_comparison.csv",
    index=False,
)


# ==========================================
# 8. SAVE PROBABILITIES
# ==========================================

probability_output = pd.DataFrame({
    "actual": y_val.to_numpy(),
})

for name, probability in predictions.items():
    safe_name = name.lower().replace(" ", "_").replace("+", "plus")
    probability_output[safe_name] = probability

probability_output.to_csv(
    REPORT_DIR / "calibration_method_predictions.csv",
    index=False,
)

print("\nExperiment completed.")
print("Reports saved in ml/reports/")
