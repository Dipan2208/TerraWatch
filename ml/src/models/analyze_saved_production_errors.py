
import pandas as pd
import numpy as np
from pathlib import Path
import math

# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

REPORTS_DIR = PROJECT_ROOT / "ml" / "reports"
RAW_FILE = (
    PROJECT_ROOT
    / "ml"
    / "data"
    / "raw"
    / "andhra_pradesh_weather_15_locations.csv"
)
PREDICTIONS_FILE = (
    REPORTS_DIR / "saved_production_point_predictions.csv"
)

# Exploratory alert budgets, NOT production thresholds.
ALERT_BUDGETS = [0.01, 0.02, 0.05, 0.10]

# The 1% budget is used for the detailed FP/FN case investigation.
PRIMARY_BUDGET = 0.01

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
RISK = "predicted_risk"

print("\nSAVED PRODUCTION MODEL ERROR ANALYSIS")
print("=" * 65)
print("Model: Saved 17-feature calibrated Logistic Regression")
print("Evaluation period: 2024-01-01 to 2025-12-31")
print("No retraining will be performed.")

# ============================================================
# 2. LOAD DATA
# ============================================================

if not PREDICTIONS_FILE.exists():
    raise FileNotFoundError(PREDICTIONS_FILE)

if not RAW_FILE.exists():
    raise FileNotFoundError(RAW_FILE)

predictions = pd.read_csv(
    PREDICTIONS_FILE,
    parse_dates=["time", "target_date"],
)

raw = pd.read_csv(
    RAW_FILE,
    parse_dates=["time"],
)

required_prediction_columns = (
    ["time", "target_date", "location", TARGET, RISK]
    + FEATURES
)

missing = [
    column
    for column in required_prediction_columns
    if column not in predictions.columns
]

if missing:
    raise ValueError(
        f"Missing prediction columns: {missing}"
    )

required_raw_columns = [
    "location",
    "time",
    "precipitation_sum",
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "wind_speed_10m_max",
]

missing_raw = [
    column
    for column in required_raw_columns
    if column not in raw.columns
]

if missing_raw:
    raise ValueError(
        f"Missing raw weather columns: {missing_raw}"
    )

if predictions.empty:
    raise ValueError("Prediction dataset is empty.")

if predictions.duplicated(
    ["location", "target_date"]
).any():
    raise ValueError("Duplicate prediction location-dates.")

if raw.duplicated(["location", "time"]).any():
    raise ValueError("Duplicate raw weather location-dates.")

if predictions[[TARGET, RISK] + FEATURES].isna().any().any():
    raise ValueError("Missing values found in prediction data.")

if not predictions[TARGET].isin([0, 1]).all():
    raise ValueError("Target must contain only 0 and 1.")

risk_values = predictions[RISK].to_numpy(dtype=float)

if not np.isfinite(risk_values).all():
    raise ValueError("Non-finite prediction risks found.")

if ((risk_values < 0) | (risk_values > 1)).any():
    raise ValueError("Prediction risks outside [0, 1].")

feature_values = predictions[FEATURES].to_numpy(dtype=float)

if not np.isfinite(feature_values).all():
    raise ValueError("Non-finite feature values found.")

# ============================================================
# 3. JOIN ACTUAL NEXT-DAY WEATHER
# ============================================================

actual_weather = raw[
    [
        "location",
        "time",
        "precipitation_sum",
        "temperature_2m_mean",
        "relative_humidity_2m_mean",
        "wind_speed_10m_max",
    ]
].rename(
    columns={
        "time": "target_date",
        "precipitation_sum": "actual_rainfall_mm",
        "temperature_2m_mean": "actual_temperature",
        "relative_humidity_2m_mean": "actual_humidity",
        "wind_speed_10m_max": "actual_wind_speed",
    }
)

df = predictions.merge(
    actual_weather,
    on=["location", "target_date"],
    how="left",
    validate="one_to_one",
)

if df["actual_rainfall_mm"].isna().any():
    raise ValueError("Some predictions have no matching actual weather.")

df["recomputed_target"] = (
    df["actual_rainfall_mm"] >= 64.5
).astype(int)

if not (
    df[TARGET] == df["recomputed_target"]
).all():
    raise ValueError("Stored labels disagree with actual rainfall.")

print("\nDATA INTEGRITY")
print("Prediction records:", len(df))
print("Locations:", df["location"].nunique())
print("Dates:", df["target_date"].nunique())
print("Positive records:", int(df[TARGET].sum()))
print("Rainfall join: PASSED")
print("Target consistency: PASSED")

# ============================================================
# 4. RANK ALL PREDICTIONS
# ============================================================

# Stable tie handling: risk descending, then date and location.
df = df.sort_values(
    [RISK, "target_date", "location"],
    ascending=[False, True, True],
    kind="mergesort",
).reset_index(drop=True)

df["risk_rank"] = np.arange(1, len(df) + 1)

df["risk_rank_percentile"] = (
    df["risk_rank"] / len(df) * 100
)

# ============================================================
# 5. ALERT-BUDGET ANALYSIS
# ============================================================

budget_results = []
primary_alert_count = None

for budget in ALERT_BUDGETS:
    alert_count = int(len(df) * budget)

    if alert_count < 1:
        raise ValueError("Alert budget selected zero records.")

    selected = df.head(alert_count)

    actual_positives = int(df[TARGET].sum())
    true_positives = int(selected[TARGET].sum())
    false_positives = alert_count - true_positives
    false_negatives = actual_positives - true_positives
    true_negatives = (
        len(df)
        - true_positives
        - false_positives
        - false_negatives
    )

    precision = (
        true_positives / alert_count
        if alert_count else 0
    )

    recall = (
        true_positives / actual_positives
        if actual_positives else 0
    )

    budget_results.append(
        {
            "alert_budget": budget,
            "alerts_selected": alert_count,
            "risk_cutoff": float(selected[RISK].iloc[-1]),
            "true_positives": true_positives,
            "false_positives": false_positives,
            "false_negatives": false_negatives,
            "true_negatives": true_negatives,
            "precision": precision,
            "recall": recall,
        }
    )

    if budget == PRIMARY_BUDGET:
        primary_alert_count = alert_count

budget_summary = pd.DataFrame(budget_results)

budget_file = (
    REPORTS_DIR
    / "saved_production_error_alert_budget.csv"
)

budget_summary.to_csv(budget_file, index=False)

print("\nALERT-BUDGET RESULTS")
print(budget_summary.to_string(index=False))

# ============================================================
# 6. DETAILED CASE ANALYSIS AT TOP 1% BUDGET
# ============================================================

if primary_alert_count is None:
    raise RuntimeError("Primary alert budget was not evaluated.")

df["selected_for_alert"] = False
df.loc[:primary_alert_count - 1, "selected_for_alert"] = True

df["error_type"] = "True Negative"

df.loc[
    (df["selected_for_alert"]) & (df[TARGET] == 1),
    "error_type",
] = "True Positive"

df.loc[
    (df["selected_for_alert"]) & (df[TARGET] == 0),
    "error_type",
] = "False Positive"

df.loc[
    (~df["selected_for_alert"]) & (df[TARGET] == 1),
    "error_type",
] = "False Negative"

errors = df[
    df["error_type"].isin(
        ["False Positive", "False Negative"]
    )
].copy()

error_columns = [
    "location",
    "time",
    "target_date",
    "risk_rank",
    "risk_rank_percentile",
    RISK,
    TARGET,
    "error_type",
    "selected_for_alert",
    "actual_rainfall_mm",
    "actual_temperature",
    "actual_humidity",
    "actual_wind_speed",
] + FEATURES

errors = errors[error_columns].sort_values(
    RISK,
    ascending=False,
)

error_file = (
    REPORTS_DIR
    / "saved_production_error_cases_top1pct.csv"
)

errors.to_csv(error_file, index=False)

print("\nTOP 1% ERROR CASES")
print("Selected alerts:", primary_alert_count)
print(
    "False positives:",
    int((errors["error_type"] == "False Positive").sum()),
)
print(
    "False negatives:",
    int((errors["error_type"] == "False Negative").sum()),
)

# ============================================================
# 7. LOCATION-WISE ERROR ANALYSIS
# ============================================================

location_rows = []

for location, group in df.groupby("location"):
    selected = group[group["selected_for_alert"]]

    positives = int(group[TARGET].sum())
    tp = int(selected[TARGET].sum())
    fp = len(selected) - tp
    fn = positives - tp

    location_rows.append(
        {
            "location": location,
            "records": len(group),
            "actual_positive_events": positives,
            "selected_alerts": len(selected),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "recall_at_top1pct": (
                tp / positives if positives else np.nan
            ),
            "maximum_predicted_risk": group[RISK].max(),
            "mean_predicted_risk": group[RISK].mean(),
        }
    )

location_summary = pd.DataFrame(location_rows)

location_file = (
    REPORTS_DIR
    / "saved_production_error_location_summary.csv"
)

location_summary.to_csv(location_file, index=False)

print("\nLOCATION-WISE RESULTS AT TOP 1%")
print(
    location_summary.sort_values(
        "false_negatives",
        ascending=False,
    ).to_string(index=False)
)

# ============================================================
# 8. WEATHER AND FEATURE PROFILES BY OUTCOME
# ============================================================

profile_columns = (
    FEATURES
    + [
        "actual_rainfall_mm",
        "actual_temperature",
        "actual_humidity",
        "actual_wind_speed",
        RISK,
    ]
)

profile_rows = []

for outcome, group in df.groupby("error_type"):
    for column in profile_columns:
        values = group[column]

        profile_rows.append(
            {
                "outcome": outcome,
                "variable": column,
                "records": len(group),
                "mean": values.mean(),
                "median": values.median(),
                "minimum": values.min(),
                "maximum": values.max(),
            }
        )

profile_summary = pd.DataFrame(profile_rows)

profile_file = (
    REPORTS_DIR
    / "saved_production_error_weather_profiles.csv"
)

profile_summary.to_csv(profile_file, index=False)

print("\nOUTCOME GROUP COUNTS")
print(df["error_type"].value_counts().to_string())

# ============================================================
# 9. DATE-WISE FALSE ALARM SUMMARY
# ============================================================

false_positive_rows = df[
    df["error_type"] == "False Positive"
]

date_summary = (
    false_positive_rows.groupby("target_date")
    .agg(
        locations_flagged=("location", "nunique"),
        mean_risk=(RISK, "mean"),
        maximum_risk=(RISK, "max"),
        mean_actual_rainfall=("actual_rainfall_mm", "mean"),
        maximum_actual_rainfall=("actual_rainfall_mm", "max"),
    )
    .reset_index()
    .sort_values(
        ["locations_flagged", "maximum_risk"],
        ascending=[False, False],
    )
)

date_file = (
    REPORTS_DIR
    / "saved_production_false_alarm_dates.csv"
)

date_summary.to_csv(date_file, index=False)

print("\nDATES WITH MOST FALSE ALERTS AT TOP 1%")
print(date_summary.head(15).to_string(index=False))

# ============================================================
# 10. SAVE COMPLETE RANKED DATA
# ============================================================

ranked_file = (
    REPORTS_DIR
    / "saved_production_ranked_error_analysis.csv"
)

df.to_csv(ranked_file, index=False)

# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("ERROR ANALYSIS COMPLETED")
print("=" * 65)

print("Evaluation records:", len(df))
print("Actual positive records:", int(df[TARGET].sum()))
print("Primary alert budget:", PRIMARY_BUDGET)
print("Primary selected alerts:", primary_alert_count)

print("\nREPORTS CREATED:")
for path in [
    budget_file,
    error_file,
    location_file,
    profile_file,
    date_file,
    ranked_file,
]:
    print(path)

print("\nIMPORTANT INTERPRETATION:")
print(
    "The top-1% selection is an exploratory ranking budget, "
    "not a production probability threshold."
)
print("No model retraining or model artifact modification performed.")
