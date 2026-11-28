
import pandas as pd
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

project_root = Path(__file__).resolve().parents[3]

input_file = (
    project_root / "ml" / "data" / "processed"
    / "andhra_pradesh_labeled_15_locations.csv"
)

output_file = (
    project_root / "ml" / "data" / "processed"
    / "andhra_pradesh_model_dataset.csv"
)

# ==========================================
# 2. LOAD DATA
# ==========================================

df = pd.read_csv(input_file, parse_dates=["time"])

df = df.sort_values(["location", "time"]).reset_index(drop=True)

print("\n--- TERRAWATCH MODEL DATASET PREPARATION ---")
print("Input records:", len(df))
print("Locations:", df["location"].nunique())

# ==========================================
# 3. CREATE NEXT-DAY TARGET
# ==========================================

# Today's label becomes tomorrow's prediction target.
df["target_date"] = (
    df.groupby("location")["time"].shift(-1)
)

df["target_heavy_rainfall"] = (
    df.groupby("location")["heavy_rainfall"].shift(-1)
)

# Keep only rows where the next day exists.
df = df.dropna(
    subset=["target_date", "target_heavy_rainfall"]
).copy()

df["target_heavy_rainfall"] = (
    df["target_heavy_rainfall"].astype(int)
)

# ==========================================
# 4. SELECT PREDICTION FEATURES
# ==========================================

feature_columns = [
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

# ==========================================
# 5. BUILD FINAL DATASET
# ==========================================

model_df = df[
    ["location", "time", "target_date"]
    + feature_columns
    + ["target_heavy_rainfall"]
].copy()

model_df = model_df.rename(
    columns={"time": "prediction_date"}
)

# ==========================================
# 6. DATA VALIDATION
# ==========================================

print("\n--- DATASET VALIDATION ---")

print("Total records:", len(model_df))
print("Unique locations:", model_df["location"].nunique())

print("\nMissing values:")
print(model_df.isnull().sum())

print("\nTarget distribution:")
print(model_df["target_heavy_rainfall"].value_counts())

print("\nTarget percentages:")
print(
    model_df["target_heavy_rainfall"]
    .value_counts(normalize=True)
    .mul(100)
    .round(3)
)

# Check that every target date is exactly one day after prediction date.
date_difference = (
    model_df["target_date"] - model_df["prediction_date"]
).dt.days

print(
    "\nAll prediction horizons are exactly one day:",
    bool((date_difference == 1).all())
)

# Check for duplicate location-prediction-date records.
duplicates = model_df.duplicated(
    subset=["location", "prediction_date"]
).sum()

print("Duplicate prediction records:", duplicates)

# ==========================================
# 7. SAVE DATASET
# ==========================================

model_df.to_csv(output_file, index=False)

print("\n==========================================")
print(" MODEL DATASET PREPARATION COMPLETED")
print("==========================================")
print("Saved at:")
print(output_file)
print("Final shape:", model_df.shape)
