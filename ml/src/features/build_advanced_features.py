
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

project_root = Path(__file__).resolve().parents[3]

input_file = (
    project_root
    / "ml"
    / "data"
    / "raw"
    / "andhra_pradesh_weather_15_locations.csv"
)

output_file = (
    project_root
    / "ml"
    / "data"
    / "processed"
    / "andhra_pradesh_advanced_model_dataset.csv"
)

report_file = (
    project_root
    / "ml"
    / "reports"
    / "advanced_feature_summary.csv"
)

output_file.parent.mkdir(parents=True, exist_ok=True)
report_file.parent.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD AND SORT DATA
# ==========================================

print("\n--- TERRAWATCH ADVANCED FEATURE ENGINEERING ---")

df = pd.read_csv(input_file)

df["time"] = pd.to_datetime(df["time"])

df = df.sort_values(
    ["location", "time"]
).reset_index(drop=True)

print("Raw records:", len(df))
print("Locations:", df["location"].nunique())


# ==========================================
# 3. HELPER FOR HISTORICAL FEATURES
# ==========================================

def previous_rolling(series, window, operation):
    """
    Calculate rolling statistics using only
    observations strictly before the prediction date.
    """

    previous_values = series.shift(1)

    rolling = previous_values.rolling(
        window=window,
        min_periods=window
    )

    if operation == "sum":
        return rolling.sum()

    if operation == "mean":
        return rolling.mean()

    if operation == "max":
        return rolling.max()

    if operation == "min":
        return rolling.min()

    raise ValueError("Unsupported rolling operation")


# ==========================================
# 4. GENERATE FEATURES PER LOCATION
# ==========================================

processed_groups = []

for location, group in df.groupby("location"):

    group = group.sort_values("time").copy()

    rainfall = group["precipitation_sum"]
    temperature = group["temperature_2m_mean"]
    humidity = group["relative_humidity_2m_mean"]
    wind = group["wind_speed_10m_max"]

    # Historical rainfall accumulation
    group["rainfall_previous_day"] = rainfall.shift(1)

    group["rainfall_previous_3_days"] = (
        previous_rolling(rainfall, 3, "sum")
    )

    group["rainfall_previous_7_days"] = (
        previous_rolling(rainfall, 7, "sum")
    )

    group["rainfall_previous_14_days"] = (
        previous_rolling(rainfall, 14, "sum")
    )

    group["rainfall_previous_30_days"] = (
        previous_rolling(rainfall, 30, "sum")
    )

    # Recent rainfall intensity
    group["rainfall_max_previous_7_days"] = (
        previous_rolling(rainfall, 7, "max")
    )

    # Number of days with measurable rainfall
    previous_rainy_days = (rainfall > 0).astype(int).shift(1)

    group["rainy_days_previous_7_days"] = (
        previous_rainy_days.rolling(
            window=7,
            min_periods=7
        ).sum()
    )

    # Historical temperature
    group["temperature_previous_day"] = temperature.shift(1)

    group["temperature_previous_3_day_avg"] = (
        previous_rolling(temperature, 3, "mean")
    )

    group["temperature_change_previous_day"] = (
        group["temperature_previous_day"]
        - group["temperature_previous_3_day_avg"]
    )

    # Historical humidity
    group["humidity_previous_day"] = humidity.shift(1)

    group["humidity_previous_3_day_avg"] = (
        previous_rolling(humidity, 3, "mean")
    )

    group["humidity_change_previous_day"] = (
        group["humidity_previous_day"]
        - group["humidity_previous_3_day_avg"]
    )

    # Historical wind
    group["wind_previous_day"] = wind.shift(1)

    group["wind_max_previous_7_days"] = (
        previous_rolling(wind, 7, "max")
    )

    # Calendar features known on prediction date
    group["month"] = group["time"].dt.month
    group["day_of_year"] = group["time"].dt.day_of_year

    # Next-day target
    group["target_date"] = group["time"].shift(-1)

    group["target_heavy_rainfall"] = (
        rainfall.shift(-1) >= 64.5
    ).astype("float")

    processed_groups.append(group)


# ==========================================
# 5. COMBINE LOCATIONS
# ==========================================

advanced_df = pd.concat(
    processed_groups,
    ignore_index=True
)

feature_columns = [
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
    "day_of_year"
]

required_columns = (
    ["time", "target_date", "location", "target_heavy_rainfall"]
    + feature_columns
)

# Remove rows without sufficient historical data
# or without a next-day target.
advanced_df = advanced_df.dropna(
    subset=required_columns
).copy()

advanced_df["target_heavy_rainfall"] = (
    advanced_df["target_heavy_rainfall"].astype(int)
)

# Retain only the model input columns and target metadata.
advanced_df = advanced_df[
    [
        "time",
        "target_date",
        "location",
        *feature_columns,
        "target_heavy_rainfall"
    ]
].copy()

advanced_df = advanced_df.sort_values(
    ["location", "time"]
).reset_index(drop=True)


# ==========================================
# 6. VALIDATION
# ==========================================

print("\n--- ADVANCED DATASET VALIDATION ---")

print("Total records:", len(advanced_df))

print(
    "Unique locations:",
    advanced_df["location"].nunique()
)

print(
    "\nRecords per location:\n",
    advanced_df["location"].value_counts().sort_index()
)

print(
    "\nDuplicate location-date records:",
    advanced_df.duplicated(
        subset=["location", "time"]
    ).sum()
)

print(
    "Missing values:",
    advanced_df.isnull().sum().sum()
)

print(
    "Target date exactly one day ahead:",
    (
        advanced_df["target_date"]
        - advanced_df["time"]
    ).eq(pd.Timedelta(days=1)).all()
)

print("\nTarget distribution:")

print(
    advanced_df["target_heavy_rainfall"]
    .value_counts()
    .sort_index()
)

print(
    "\nPositive class percentage:",
    round(
        advanced_df["target_heavy_rainfall"].mean() * 100,
        4
    ),
    "%"
)


# ==========================================
# 7. FEATURE SUMMARY
# ==========================================

summary = advanced_df[feature_columns].describe().T

summary.index.name = "feature"

summary.to_csv(report_file)


# ==========================================
# 8. SAVE DATASET
# ==========================================

advanced_df.to_csv(
    output_file,
    index=False
)

print("\nAdvanced feature engineering completed!")

print("Dataset saved at:", output_file)
print("Feature summary saved at:", report_file)

print("\nTotal engineered features:", len(feature_columns))

print("\nFeatures used:")

for feature in feature_columns:
    print("-", feature)

print("\nIMPORTANT:")
print("All weather predictors use historical observations only.")
print("The next-day target is stored separately.")
print("This is a retrospective historical prediction dataset.")
