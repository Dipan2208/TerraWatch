
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

from xgboost import XGBClassifier


# ==========================================================
# 1. PATHS AND CONFIGURATION
# ==========================================================

project_root = Path(__file__).resolve().parents[3]

data_path = (
    project_root
    / "ml"
    / "data"
    / "processed"
    / "andhra_pradesh_advanced_model_dataset.csv"
)

report_dir = project_root / "ml" / "reports"
report_dir.mkdir(parents=True, exist_ok=True)

output_path = report_dir / "xgboost_comparison_predictions.csv"

target_column = "target_heavy_rainfall"
date_column = "target_date"
location_column = "location"

numeric_features = [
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

feature_columns = numeric_features + [location_column]


# ==========================================================
# 2. LOAD AND VALIDATE DATA
# ==========================================================

print("\n========== TERRAWATCH: LOGISTIC vs XGBOOST ==========\n")

df = pd.read_csv(data_path)

df[date_column] = pd.to_datetime(df[date_column])
df[target_column] = df[target_column].astype(int)

required_columns = feature_columns + [date_column, target_column]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

if df[required_columns].isnull().any().any():
    raise ValueError("Missing values found in required experiment columns.")

if not set(df[target_column].unique()).issubset({0, 1}):
    raise ValueError("Target must contain only 0 and 1.")

print("Dataset loaded:", data_path.name)
print("Total records:", len(df))
print("Locations:", df[location_column].nunique())
print("Positive events:", int(df[target_column].sum()))


# ==========================================================
# 3. CHRONOLOGICAL TRAIN / CALIBRATION / VALIDATION SPLIT
# ==========================================================

train_df = df[df[date_column] <= "2019-12-31"].copy()

calibration_df = df[
    (df[date_column] >= "2020-01-01")
    & (df[date_column] <= "2021-12-31")
].copy()

validation_df = df[
    (df[date_column] >= "2022-01-01")
    & (df[date_column] <= "2023-12-31")
].copy()

# The 2024–2025 test period is deliberately not loaded
# into any training, calibration, or model-selection step.

print("\n========== TEMPORAL SPLIT ==========")

for name, split in [
    ("Training", train_df),
    ("Calibration", calibration_df),
    ("Validation", validation_df),
]:
    print(
        f"{name}: {len(split)} records | "
        f"{int(split[target_column].sum())} positive cases"
    )

if min(len(train_df), len(calibration_df), len(validation_df)) == 0:
    raise ValueError("One or more temporal splits are empty.")

if calibration_df[target_column].nunique() != 2:
    raise ValueError("Calibration data must contain both target classes.")

if validation_df[target_column].nunique() != 2:
    raise ValueError("Validation data must contain both target classes.")


X_train = train_df[feature_columns]
y_train = train_df[target_column]

X_cal = calibration_df[feature_columns]
y_cal = calibration_df[target_column]

X_val = validation_df[feature_columns]
y_val = validation_df[target_column]


# ==========================================================
# 4. PREPROCESSING
# ==========================================================

logistic_preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric_features,
        ),
        (
            "location",
            OneHotEncoder(handle_unknown="ignore"),
            [location_column],
        ),
    ]
)

xgboost_preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            SimpleImputer(strategy="median"),
            numeric_features,
        ),
        (
            "location",
            OneHotEncoder(handle_unknown="ignore"),
            [location_column],
        ),
    ]
)


# ==========================================================
# 5. LOGISTIC REGRESSION BASELINE
# ==========================================================

print("\n========== TRAINING LOGISTIC REGRESSION ==========")

logistic_model = Pipeline([
    ("preprocessor", logistic_preprocessor),
    (
        "classifier",
        LogisticRegression(
            class_weight="balanced",
            max_iter=3000,
            random_state=42,
        ),
    ),
])

logistic_model.fit(X_train, y_train)

print("Logistic Regression training complete.")


# ==========================================================
# 6. XGBOOST MODEL
# ==========================================================

print("\n========== TRAINING XGBOOST ==========")

negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())

if positive_count == 0:
    raise ValueError("Training data contains no positive cases.")

scale_pos_weight = negative_count / positive_count

print("Training negatives:", negative_count)
print("Training positives:", positive_count)
print("XGBoost scale_pos_weight:", round(scale_pos_weight, 3))

xgboost_model = Pipeline([
    ("preprocessor", xgboost_preprocessor),
    (
        "classifier",
        XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=400,
            max_depth=3,
            learning_rate=0.03,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5,
            gamma=0.1,
            scale_pos_weight=scale_pos_weight,
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
        ),
    ),
])

xgboost_model.fit(X_train, y_train)

print("XGBoost training complete.")


# ==========================================================
# 7. RAW VALIDATION PROBABILITIES
# ==========================================================

print("\n========== GENERATING RAW PREDICTIONS ==========")

logistic_raw = logistic_model.predict_proba(X_val)[:, 1]
xgboost_raw = xgboost_model.predict_proba(X_val)[:, 1]


# ==========================================================
# 8. TEMPORAL SIGMOID CALIBRATION
# ==========================================================

print("\n========== CALIBRATING ON 2020–2021 ONLY ==========")

logistic_calibrated = CalibratedClassifierCV(
    estimator=FrozenEstimator(logistic_model),
    method="sigmoid",
)

xgboost_calibrated = CalibratedClassifierCV(
    estimator=FrozenEstimator(xgboost_model),
    method="sigmoid",
)

logistic_calibrated.fit(X_cal, y_cal)
xgboost_calibrated.fit(X_cal, y_cal)

logistic_probability = logistic_calibrated.predict_proba(X_val)[:, 1]
xgboost_probability = xgboost_calibrated.predict_proba(X_val)[:, 1]

print("Both models calibrated successfully.")


# ==========================================================
# 9. EVALUATION FUNCTION
# ==========================================================

def evaluate_model(name, raw_probability, calibrated_probability):

    ap = average_precision_score(y_val, raw_probability)
    roc = roc_auc_score(y_val, raw_probability)

    brier = brier_score_loss(y_val, calibrated_probability)

    print(f"\n--- {name} ---")
    print(f"Average Precision (PR-AUC): {ap:.6f}")
    print(f"ROC-AUC:                    {roc:.6f}")
    print(f"Calibrated Brier Score:     {brier:.6f}")
    print(f"Mean calibrated probability: {calibrated_probability.mean():.6f}")

    print("\nThreshold analysis:")

    for threshold in [0.005, 0.01, 0.02]:

        predictions = (
            calibrated_probability >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val,
            predictions,
            labels=[0, 1],
        ).ravel()

        precision = precision_score(
            y_val,
            predictions,
            zero_division=0,
        )

        recall = recall_score(
            y_val,
            predictions,
            zero_division=0,
        )

        f1 = f1_score(
            y_val,
            predictions,
            zero_division=0,
        )

        print(
            f"\nThreshold: {threshold:.3f}"
            f"\n  Alerts:    {int(predictions.sum())}"
            f"\n  TP:        {tp}"
            f"\n  FP:        {fp}"
            f"\n  FN:        {fn}"
            f"\n  TN:        {tn}"
            f"\n  Precision: {precision:.6f}"
            f"\n  Recall:    {recall:.6f}"
            f"\n  F1:        {f1:.6f}"
        )

    return {
        "model": name,
        "average_precision": ap,
        "roc_auc": roc,
        "calibrated_brier": brier,
        "mean_calibrated_probability": calibrated_probability.mean(),
    }


# ==========================================================
# 10. COMPARE MODELS
# ==========================================================

print("\n========== VALIDATION RESULTS ==========")

logistic_results = evaluate_model(
    "17-Feature Logistic Regression + Sigmoid",
    logistic_raw,
    logistic_probability,
)

xgboost_results = evaluate_model(
    "17-Feature XGBoost + Sigmoid",
    xgboost_raw,
    xgboost_probability,
)


# ==========================================================
# 11. SAVE VALIDATION PREDICTIONS
# ==========================================================

predictions_df = validation_df[
    [date_column, "location", target_column]
].copy()

predictions_df = predictions_df.rename(
    columns={
        date_column: "target_date",
        target_column: "actual_heavy_rainfall",
    }
)

predictions_df["logistic_raw_probability"] = logistic_raw
predictions_df["logistic_calibrated_probability"] = logistic_probability

predictions_df["xgboost_raw_probability"] = xgboost_raw
predictions_df["xgboost_calibrated_probability"] = xgboost_probability

predictions_df.to_csv(output_path, index=False)


# ==========================================================
# 12. FINAL SUMMARY
# ==========================================================

summary_df = pd.DataFrame([
    logistic_results,
    xgboost_results,
])

print("\n========== MODEL COMPARISON SUMMARY ==========")
print(summary_df.to_string(index=False))

print("\nValidation prevalence:", round(float(y_val.mean()), 6))
print("Constant-prevalence Brier:", round(float(y_val.mean() * (1 - y_val.mean())), 6))

print("\nSaved predictions to:")
print(output_path)

print("\n========== EXPERIMENT COMPLETE ==========")
