
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)

# ==========================================================
# 1. PATHS AND CONFIGURATION
# ==========================================================

project_root = Path(__file__).resolve().parents[3]

input_path = (
    project_root
    / "ml"
    / "reports"
    / "xgboost_comparison_predictions.csv"
)

report_dir = project_root / "ml" / "reports"
report_dir.mkdir(parents=True, exist_ok=True)

ALERT_THRESHOLD = 0.005

# ==========================================================
# 2. LOAD VALIDATION PREDICTIONS
# ==========================================================

print("\n========== TERRAWATCH SPATIOTEMPORAL AUDIT ==========\n")

df = pd.read_csv(input_path)
df["target_date"] = pd.to_datetime(df["target_date"])

required_columns = [
    "target_date",
    "location",
    "actual_heavy_rainfall",
    "logistic_calibrated_probability",
    "xgboost_calibrated_probability",
]

missing = [c for c in required_columns if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

if df[required_columns].isnull().any().any():
    raise ValueError("Missing values found in audit data.")

df["year"] = df["target_date"].dt.year
df["month"] = df["target_date"].dt.month

print("Records:", len(df))
print("Locations:", df["location"].nunique())
print("Positive location-days:", int(df["actual_heavy_rainfall"].sum()))
print("Date range:", df["target_date"].min(), "to", df["target_date"].max())
print("Alert threshold:", ALERT_THRESHOLD)


# ==========================================================
# 3. REUSABLE METRICS FUNCTION
# ==========================================================

def calculate_metrics(group, probability_column):

    actual = group["actual_heavy_rainfall"].astype(int)
    probability = group[probability_column].astype(float)

    predictions = (probability >= ALERT_THRESHOLD).astype(int)

    tp = int(((actual == 1) & (predictions == 1)).sum())
    fp = int(((actual == 0) & (predictions == 1)).sum())
    fn = int(((actual == 1) & (predictions == 0)).sum())
    tn = int(((actual == 0) & (predictions == 0)).sum())

    if actual.nunique() == 2:
        ap = average_precision_score(actual, probability)
        roc = roc_auc_score(actual, probability)
    elif actual.sum() == 0:
        ap = np.nan
        roc = np.nan
    else:
        ap = average_precision_score(actual, probability)
        roc = np.nan

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    return {
        "records": len(group),
        "actual_positive": int(actual.sum()),
        "alerts": int(predictions.sum()),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision_at_threshold": precision,
        "recall_at_threshold": recall,
        "average_precision": ap,
        "roc_auc": roc,
    }


# ==========================================================
# 4. YEAR-WISE GENERALISATION
# ==========================================================

year_rows = []

for year, group in df.groupby("year"):

    for model_name, probability_column in [
        ("Logistic", "logistic_calibrated_probability"),
        ("XGBoost", "xgboost_calibrated_probability"),
    ]:

        result = calculate_metrics(group, probability_column)
        result["year"] = year
        result["model"] = model_name

        year_rows.append(result)

year_summary = pd.DataFrame(year_rows)

year_output = report_dir / "yearwise_model_performance.csv"
year_summary.to_csv(year_output, index=False)

print("\n========== YEAR-WISE PERFORMANCE ==========")
print(
    year_summary[
        [
            "year",
            "model",
            "actual_positive",
            "alerts",
            "TP",
            "FP",
            "FN",
            "average_precision",
            "roc_auc",
        ]
    ].to_string(index=False)
)


# ==========================================================
# 5. LOCATION-WISE ERROR ANALYSIS
# ==========================================================

location_rows = []

for location, group in df.groupby("location"):

    for model_name, probability_column in [
        ("Logistic", "logistic_calibrated_probability"),
        ("XGBoost", "xgboost_calibrated_probability"),
    ]:

        result = calculate_metrics(group, probability_column)
        result["location"] = location
        result["model"] = model_name

        location_rows.append(result)

location_summary = pd.DataFrame(location_rows)

location_output = report_dir / "locationwise_model_performance.csv"
location_summary.to_csv(location_output, index=False)

print("\n========== LOCATION-WISE PERFORMANCE ==========")
print(
    location_summary[
        [
            "location",
            "model",
            "actual_positive",
            "alerts",
            "TP",
            "FP",
            "FN",
            "precision_at_threshold",
            "recall_at_threshold",
        ]
    ].to_string(index=False)
)


# ==========================================================
# 6. MONTH-OF-YEAR ANALYSIS
# ==========================================================

month_rows = []

for month, group in df.groupby("month"):

    for model_name, probability_column in [
        ("Logistic", "logistic_calibrated_probability"),
        ("XGBoost", "xgboost_calibrated_probability"),
    ]:

        result = calculate_metrics(group, probability_column)
        result["month"] = month
        result["model"] = model_name

        month_rows.append(result)

month_summary = pd.DataFrame(month_rows)

month_output = report_dir / "monthwise_model_performance.csv"
month_summary.to_csv(month_output, index=False)

print("\n========== MONTH-OF-YEAR PERFORMANCE ==========")
print(
    month_summary[
        [
            "month",
            "model",
            "actual_positive",
            "alerts",
            "TP",
            "FP",
            "FN",
            "average_precision",
        ]
    ].to_string(index=False)
)


# ==========================================================
# 7. CROSS-LOCATION POSITIVE DATE ANALYSIS
# ==========================================================

date_summary = (
    df.groupby("target_date")
    .agg(
        positive_location_count=("actual_heavy_rainfall", "sum"),
        positive_locations=(
            "location",
            lambda values: ", ".join(
                sorted(
                    df.loc[
                        values.index[
                            df.loc[values.index, "actual_heavy_rainfall"] == 1
                        ],
                        "location",
                    ].unique()
                )
            ),
        ),
    )
    .reset_index()
)

positive_dates = date_summary[
    date_summary["positive_location_count"] > 0
].copy()

positive_dates = positive_dates.sort_values("target_date")

# Identify consecutive dates on which at least one location
# recorded a positive label. These are date clusters, NOT
# confirmed independent meteorological weather systems.

positive_dates["date_gap"] = (
    positive_dates["target_date"].diff().dt.days
)

positive_dates["cluster_id"] = (
    positive_dates["date_gap"].isna()
    | (positive_dates["date_gap"] > 1)
).cumsum()

cluster_summary = (
    positive_dates.groupby("cluster_id")
    .agg(
        start_date=("target_date", "min"),
        end_date=("target_date", "max"),
        positive_dates=("target_date", "count"),
        total_positive_location_days=("positive_location_count", "sum"),
        max_locations_on_one_date=("positive_location_count", "max"),
        locations_involved=("positive_locations", lambda x: "; ".join(x)),
    )
    .reset_index(drop=True)
)

date_output = report_dir / "cross_location_positive_dates.csv"
cluster_output = report_dir / "cross_location_date_clusters.csv"

positive_dates.to_csv(date_output, index=False)
cluster_summary.to_csv(cluster_output, index=False)

print("\n========== CROSS-LOCATION POSITIVE DATES ==========")
print("Dates with at least one positive location:", len(positive_dates))
print(
    "Dates with multiple positive locations:",
    int((positive_dates["positive_location_count"] > 1).sum()),
)

print("\n========== CONSECUTIVE POSITIVE DATE CLUSTERS ==========")
print("Number of date clusters:", len(cluster_summary))
print(cluster_summary.to_string(index=False))


# ==========================================================
# 8. FINAL SUMMARY
# ==========================================================

print("\n========== AUDIT FILES SAVED ==========")

for path in [
    year_output,
    location_output,
    month_output,
    date_output,
    cluster_output,
]:
    print(path)

print("\n========== AUDIT COMPLETE ==========")
