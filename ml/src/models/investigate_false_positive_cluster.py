
import pandas as pd
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

project_root = Path(__file__).resolve().parents[3]

reports_dir = project_root / "ml" / "reports"

predictions_file = (
    reports_dir / "validation_predictions.csv"
)

advanced_file = (
    project_root
    / "ml"
    / "data"
    / "processed"
    / "andhra_pradesh_advanced_model_dataset.csv"
)

raw_file = (
    project_root
    / "ml"
    / "data"
    / "raw"
    / "andhra_pradesh_weather_15_locations.csv"
)

output_file = (
    reports_dir / "false_positive_weather_investigation.csv"
)


# ==========================================
# 2. LOAD DATA
# ==========================================

print("\n--- TERRAWATCH FALSE-POSITIVE INVESTIGATION ---")

predictions = pd.read_csv(predictions_file)
advanced = pd.read_csv(advanced_file)
raw = pd.read_csv(raw_file)

for frame in [predictions, advanced, raw]:
    frame["time"] = pd.to_datetime(frame["time"])

predictions["target_date"] = pd.to_datetime(
    predictions["target_date"]
)

# ==========================================
# 3. SELECT FALSE POSITIVES
# ==========================================

false_positives = predictions[
    predictions["result"] == "False Positive"
].copy()

print("Total false positives:", len(false_positives))

# ==========================================
# 4. JOIN HISTORICAL FEATURES
# ==========================================

feature_columns = [
    "rainfall_previous_day",
    "rainfall_previous_3_days",
    "rainfall_previous_7_days",
    "temperature_previous_day",
    "temperature_previous_3_day_avg",
    "humidity_previous_day",
    "humidity_previous_3_day_avg",
    "wind_previous_day",
    "month",
    "day_of_year"
]

feature_data = advanced[
    ["location", "time"] + feature_columns
].copy()

investigation = false_positives.merge(
    feature_data,
    on=["location", "time"],
    how="left",
    validate="one_to_one"
)

# ==========================================
# 5. JOIN ACTUAL NEXT-DAY WEATHER
# ==========================================

actual_weather = raw[
    [
        "location",
        "time",
        "precipitation_sum",
        "temperature_2m_mean",
        "relative_humidity_2m_mean",
        "wind_speed_10m_max"
    ]
].copy()

actual_weather = actual_weather.rename(
    columns={
        "time": "target_date",
        "precipitation_sum": "actual_rainfall_mm",
        "temperature_2m_mean": "actual_temperature",
        "relative_humidity_2m_mean": "actual_humidity",
        "wind_speed_10m_max": "actual_wind_speed"
    }
)

investigation = investigation.merge(
    actual_weather,
    on=["location", "target_date"],
    how="left",
    validate="one_to_one"
)

# ==========================================
# 6. CHECK LABEL CONSISTENCY
# ==========================================

investigation["recomputed_target"] = (
    investigation["actual_rainfall_mm"] >= 64.5
).astype(int)

investigation["label_matches_rainfall"] = (
    investigation["recomputed_target"] == 0
)

print("\n--- LABEL CONSISTENCY ---")

print(
    "Records with matching negative labels:",
    investigation["label_matches_rainfall"].sum()
)

print(
    "Records with inconsistent labels:",
    (~investigation["label_matches_rainfall"]).sum()
)

# ==========================================
# 7. DECEMBER 2023 CLUSTER
# ==========================================

cluster = investigation[
    investigation["target_date"].between(
        "2023-12-01",
        "2023-12-31"
    )
].copy()

print("\n--- DECEMBER 2023 FALSE POSITIVES ---")

print(
    cluster[
        [
            "location",
            "target_date",
            "predicted_probability",
            "actual_rainfall_mm",
            "rainfall_previous_day",
            "rainfall_previous_3_days",
            "rainfall_previous_7_days",
            "humidity_previous_day",
            "actual_humidity"
        ]
    ].sort_values(
        "predicted_probability",
        ascending=False
    ).to_string(index=False)
)

# ==========================================
# 8. DATE-WISE CLUSTER SUMMARY
# ==========================================

date_summary = (
    investigation.groupby("target_date")
    .agg(
        locations_flagged=("location", "nunique"),
        average_prediction_score=(
            "predicted_probability", "mean"
        ),
        maximum_prediction_score=(
            "predicted_probability", "max"
        ),
        average_actual_rainfall=(
            "actual_rainfall_mm", "mean"
        ),
        maximum_actual_rainfall=(
            "actual_rainfall_mm", "max"
        )
    )
    .sort_values(
        "locations_flagged",
        ascending=False
    )
)

print("\n--- DATES WITH MOST FALSE ALARMS ---")
print(date_summary.head(15).to_string())

# ==========================================
# 9. SAVE INVESTIGATION
# ==========================================

investigation.to_csv(
    output_file,
    index=False
)

print("\nInvestigation completed!")
print("Report saved at:", output_file)

print("\nNo model was retrained.")
print("The 2024-2025 test period remains untouched.")
