
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


# ==========================================================
# 1. PATHS
# ==========================================================

project_root = Path(__file__).resolve().parents[3]

dataset_path = (
    project_root
    / "ml"
    / "data"
    / "processed"
    / "andhra_pradesh_advanced_model_dataset.csv"
)

predictions_path = (
    project_root
    / "ml"
    / "reports"
    / "xgboost_comparison_predictions.csv"
)

report_dir = project_root / "ml" / "reports"
report_dir.mkdir(parents=True, exist_ok=True)

point_output = report_dir / "location_month_point_benchmark.csv"
daily_output = report_dir / "location_month_daily_benchmark.csv"
prediction_output = report_dir / "location_month_validation_predictions.csv"


# ==========================================================
# 2. LOAD DATA
# ==========================================================

print("\n========== TERRAWATCH LOCATION-MONTH BENCHMARK ==========\n")

df = pd.read_csv(dataset_path)
df["target_date"] = pd.to_datetime(df["target_date"])

predictions = pd.read_csv(predictions_path)
predictions["target_date"] = pd.to_datetime(predictions["target_date"])

required_dataset_columns = [
    "target_date",
    "location",
    "target_heavy_rainfall",
]

required_prediction_columns = [
    "target_date",
    "location",
    "actual_heavy_rainfall",
    "logistic_calibrated_probability",
    "xgboost_calibrated_probability",
]

for column in required_dataset_columns:
    if column not in df.columns:
        raise ValueError(f"Dataset missing column: {column}")

for column in required_prediction_columns:
    if column not in predictions.columns:
        raise ValueError(f"Prediction file missing column: {column}")


# ==========================================================
# 3. TEMPORAL SPLIT
# ==========================================================

train = df[df["target_date"] <= "2019-12-31"].copy()

validation = df[
    (df["target_date"] >= "2022-01-01")
    & (df["target_date"] <= "2023-12-31")
].copy()

train["month"] = train["target_date"].dt.month
validation["month"] = validation["target_date"].dt.month

print("Training location-days:", len(train))
print("Training positive location-days:", int(train["target_heavy_rainfall"].sum()))

print("Validation location-days:", len(validation))
print("Validation positive location-days:", int(validation["target_heavy_rainfall"].sum()))

if train.empty or validation.empty:
    raise ValueError("Training or validation split is empty.")

if train["target_heavy_rainfall"].nunique() != 2:
    raise ValueError("Training data must contain both target classes.")


# ==========================================================
# 4. TRAINING-ONLY CLIMATOLOGY BASELINES
# ==========================================================

# Beta(1,1) smoothing:
# (positive cases + 1) / (observations + 2)

global_prevalence = train["target_heavy_rainfall"].mean()

# A. Historical frequency for each location
location_stats = (
    train.groupby("location")["target_heavy_rainfall"]
    .agg(["sum", "count"])
    .reset_index()
)

location_stats["location_climatology"] = (
    (location_stats["sum"] + 1)
    / (location_stats["count"] + 2)
)

# B. Historical frequency for each month, across all locations
month_stats = (
    train.groupby("month")["target_heavy_rainfall"]
    .agg(["sum", "count"])
    .reset_index()
)

month_stats["month_climatology"] = (
    (month_stats["sum"] + 1)
    / (month_stats["count"] + 2)
)

# C. Historical frequency for each location-month combination
location_month_stats = (
    train.groupby(["location", "month"])["target_heavy_rainfall"]
    .agg(["sum", "count"])
    .reset_index()
)

location_month_stats["location_month_climatology"] = (
    (location_month_stats["sum"] + 1)
    / (location_month_stats["count"] + 2)
)

# Add training-only baselines to validation records
validation = validation.merge(
    location_stats[["location", "location_climatology"]],
    on="location",
    how="left",
    validate="many_to_one",
)

validation = validation.merge(
    month_stats[["month", "month_climatology"]],
    on="month",
    how="left",
    validate="many_to_one",
)

validation = validation.merge(
    location_month_stats[
        ["location", "month", "location_month_climatology"]
    ],
    on=["location", "month"],
    how="left",
    validate="many_to_one",
)

# Any unseen combination falls back to training prevalence.
baseline_columns = [
    "location_climatology",
    "month_climatology",
    "location_month_climatology",
]

for column in baseline_columns:
    validation[column] = validation[column].fillna(global_prevalence)


# ==========================================================
# 5. MERGE ML PREDICTIONS
# ==========================================================

validation = validation.merge(
    predictions[
        [
            "target_date",
            "location",
            "actual_heavy_rainfall",
            "logistic_calibrated_probability",
            "xgboost_calibrated_probability",
        ]
    ],
    on=["target_date", "location"],
    how="left",
    validate="one_to_one",
)

if validation[
    [
        "actual_heavy_rainfall",
        "logistic_calibrated_probability",
        "xgboost_calibrated_probability",
    ]
].isnull().any().any():
    raise ValueError("Missing ML predictions after merge.")

if not (
    validation["target_heavy_rainfall"]
    == validation["actual_heavy_rainfall"]
).all():
    raise ValueError("Actual labels do not match between the two files.")


# ==========================================================
# 6. POINT-LEVEL MODEL COMPARISON
# ==========================================================

print("\n========== LOCATION-DAY RANKING COMPARISON ==========")

point_scores = {
    "Constant training prevalence": None,
    "Location climatology": "location_climatology",
    "Month climatology": "month_climatology",
    "Location-month climatology": "location_month_climatology",
    "Logistic Regression": "logistic_calibrated_probability",
    "XGBoost": "xgboost_calibrated_probability",
}

y_point = validation["target_heavy_rainfall"].astype(int)

point_results = []

for model_name, column in point_scores.items():

    if column is None:
        scores = pd.Series(
            global_prevalence,
            index=validation.index,
        )
    else:
        scores = validation[column]

    ap = average_precision_score(y_point, scores)
    roc = roc_auc_score(y_point, scores)

    point_results.append({
        "model": model_name,
        "average_precision": ap,
        "roc_auc": roc,
    })

    print(f"\n{model_name}")
    print(f"Average Precision: {ap:.6f}")
    print(f"ROC-AUC:           {roc:.6f}")


# ==========================================================
# 7. AGGREGATE LOCATION SCORES INTO DAILY REGIONAL SCORES
# ==========================================================

daily_validation = (
    validation.groupby("target_date")
    .agg(
        actual_daily_event=("target_heavy_rainfall", "max"),

        location_climatology_score=(
            "location_climatology", "max"
        ),

        month_climatology_score=(
            "month_climatology", "max"
        ),

        location_month_climatology_score=(
            "location_month_climatology", "max"
        ),

        logistic_daily_score=(
            "logistic_calibrated_probability", "max"
        ),

        xgboost_daily_score=(
            "xgboost_calibrated_probability", "max"
        ),
    )
    .reset_index()
)

train_daily = (
    train.groupby("target_date")
    .agg(
        actual_daily_event=("target_heavy_rainfall", "max")
    )
    .reset_index()
)

daily_training_prevalence = train_daily["actual_daily_event"].mean()

daily_validation["constant_daily_prevalence"] = (
    daily_training_prevalence
)


# ==========================================================
# 8. DAILY REGIONAL RANKING COMPARISON
# ==========================================================

print("\n========== DAILY REGIONAL RANKING COMPARISON ==========")

daily_score_columns = {
    "Constant daily prevalence": "constant_daily_prevalence",
    "Location climatology (daily maximum)": "location_climatology_score",
    "Month climatology (daily maximum)": "month_climatology_score",
    "Location-month climatology (daily maximum)": "location_month_climatology_score",
    "Logistic Regression (daily maximum)": "logistic_daily_score",
    "XGBoost (daily maximum)": "xgboost_daily_score",
}

y_daily = daily_validation["actual_daily_event"].astype(int)

daily_results = []

for model_name, column in daily_score_columns.items():

    scores = daily_validation[column]

    ap = average_precision_score(y_daily, scores)
    roc = roc_auc_score(y_daily, scores)

    daily_results.append({
        "model": model_name,
        "average_precision": ap,
        "roc_auc": roc,
    })

    print(f"\n{model_name}")
    print(f"Average Precision: {ap:.6f}")
    print(f"ROC-AUC:           {roc:.6f}")


# ==========================================================
# 9. SAVE REPORTS
# ==========================================================

point_results_df = pd.DataFrame(point_results)
daily_results_df = pd.DataFrame(daily_results)

point_results_df.to_csv(point_output, index=False)
daily_results_df.to_csv(daily_output, index=False)

validation.to_csv(prediction_output, index=False)

print("\n========== POINT-LEVEL SUMMARY ==========")
print(point_results_df.to_string(index=False))

print("\n========== DAILY SUMMARY ==========")
print(daily_results_df.to_string(index=False))

print("\nValidation location-day prevalence:", round(float(y_point.mean()), 6))
print("Validation daily event prevalence:", round(float(y_daily.mean()), 6))

print("\n========== REPORTS SAVED ==========")
print(point_output)
print(daily_output)
print(prediction_output)

print("\n========== BENCHMARK COMPLETE ==========")
