
from pathlib import Path

import pandas as pd

from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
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
# 1. PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = (
    ROOT / "ml" / "data" / "processed"
    / "andhra_pradesh_advanced_model_dataset.csv"
)

REPORT_DIR = ROOT / "ml" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATA
# ==========================================

df = pd.read_csv(DATA_PATH)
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

feature_columns = numeric_features + categorical_features

X = df[feature_columns]
y = df["target_heavy_rainfall"].astype(int)


# ==========================================
# 3. CHRONOLOGICAL SPLIT
# ==========================================

train_mask = df["target_date"].between(
    "2015-01-01", "2019-12-31"
)

calibration_mask = df["target_date"].between(
    "2020-01-01", "2021-12-31"
)

validation_mask = df["target_date"].between(
    "2022-01-01", "2023-12-31"
)

X_train, y_train = X.loc[train_mask], y.loc[train_mask]
X_cal, y_cal = X.loc[calibration_mask], y.loc[calibration_mask]
X_val, y_val = X.loc[validation_mask], y.loc[validation_mask]

print("\n--- TEMPORAL DATA SPLIT ---")

for name, labels in [
    ("Training", y_train),
    ("Calibration", y_cal),
    ("Validation", y_val),
]:
    print(
        f"{name}: {len(labels)} records | "
        f"{int(labels.sum())} positive events"
    )


# ==========================================
# 4. PREPROCESSING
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
# 5. BUILD MODELS
# ==========================================

def build_model(class_weight):
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            class_weight=class_weight,
            max_iter=3000,
            random_state=42,
        )),
    ])


models = {
    "Balanced Logistic": build_model("balanced"),
    "Unweighted Logistic": build_model(None),
}


# ==========================================
# 6. TRAIN BASE MODELS
# ==========================================

print("\n--- TRAINING BASE MODELS ---")

for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train, y_train)


# ==========================================
# 7. GENERATE CALIBRATION PREDICTIONS
# ==========================================

predictions = {}

print("\n--- CALIBRATION METHODS ---")

for name, model in models.items():

    # Uncalibrated future validation predictions
    predictions[name] = model.predict_proba(X_val)[:, 1]

    for method in ["sigmoid", "isotonic"]:

        print(f"Fitting {name} + {method}...")

        calibrated_model = CalibratedClassifierCV(
            estimator=FrozenEstimator(model),
            method=method,
        )

        # Fit calibration mapping ONLY on 2020-2021
        calibrated_model.fit(X_cal, y_cal)

        # Evaluate ONLY on 2022-2023
        calibrated_probabilities = (
            calibrated_model.predict_proba(X_val)[:, 1]
        )

        predictions[f"{name} + {method}"] = (
            calibrated_probabilities
        )


# ==========================================
# 8. EVALUATION
# ==========================================

rows = []

for name, probabilities in predictions.items():

    predicted_classes = (probabilities >= 0.5).astype(int)

    rows.append({
        "model": name,
        "average_precision": average_precision_score(
            y_val, probabilities
        ),
        "roc_auc": roc_auc_score(y_val, probabilities),
        "brier_score": brier_score_loss(
            y_val, probabilities
        ),
        "predicted_positive_at_0_5": int(
            predicted_classes.sum()
        ),
        "actual_positive": int(y_val.sum()),
        "mean_predicted_probability": float(
            probabilities.mean()
        ),
    })


results = pd.DataFrame(rows)

print("\n--- TEMPORAL CALIBRATION RESULTS ---")
print(results.to_string(index=False))

results.to_csv(
    REPORT_DIR / "temporal_calibration_comparison.csv",
    index=False,
)


# ==========================================
# 9. SAVE VALIDATION PROBABILITIES
# ==========================================

output = pd.DataFrame({
    "actual": y_val.to_numpy(),
})

for name, probabilities in predictions.items():

    safe_name = (
        name.lower()
        .replace(" ", "_")
        .replace("+", "plus")
    )

    output[safe_name] = probabilities


output.to_csv(
    REPORT_DIR / "temporal_calibration_predictions.csv",
    index=False,
)


# ==========================================
# 10. CALIBRATION BIN ANALYSIS
# ==========================================

for name, probabilities in predictions.items():

    if "sigmoid" not in name and "isotonic" not in name:
        continue

    calibration_data = pd.DataFrame({
        "actual": y_val.to_numpy(),
        "probability": probabilities,
    })

    calibration_data["probability_bin"] = pd.cut(
        calibration_data["probability"],
        bins=[
            0, 0.001, 0.0025, 0.005, 0.01,
            0.025, 0.05, 0.1, 0.25, 0.5, 1.0
        ],
        include_lowest=True,
    )

    calibration_summary = (
        calibration_data.groupby(
            "probability_bin",
            observed=False
        )
        .agg(
            records=("actual", "size"),
            actual_events=("actual", "sum"),
            observed_event_rate=("actual", "mean"),
            mean_predicted_probability=("probability", "mean"),
        )
        .reset_index()
    )

    print(f"\n--- CALIBRATION BINS: {name} ---")
    print(calibration_summary.to_string(index=False))


print("\nTemporal calibration experiment completed.")
print("Reports saved in ml/reports/")
