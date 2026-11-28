
import pandas as pd
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

project_root = Path(__file__).resolve().parents[3]

input_file = (
    project_root / "ml" / "data" / "processed"
    / "andhra_pradesh_features_15_locations.csv"
)

output_file = (
    project_root / "ml" / "data" / "processed"
    / "andhra_pradesh_labeled_15_locations.csv"
)

# ==========================================
# 2. LOAD FEATURE DATASET
# ==========================================

df = pd.read_csv(input_file, parse_dates=["time"])

print("\n--- TERRAWATCH HEAVY RAINFALL TARGET CREATION ---")

print("Input records:", len(df))
print("Locations:", df["location"].nunique())

# ==========================================
# 3. CREATE HEAVY RAINFALL TARGET
# ==========================================

# IMD heavy rainfall threshold:
# Daily rainfall >= 64.5 mm

HEAVY_RAINFALL_THRESHOLD = 64.5

df["heavy_rainfall"] = (
    df["precipitation_sum"] >= HEAVY_RAINFALL_THRESHOLD
).astype(int)

# ==========================================
# 4. OVERALL TARGET DISTRIBUTION
# ==========================================

print("\n--- OVERALL TARGET DISTRIBUTION ---")

target_counts = df["heavy_rainfall"].value_counts().sort_index()

print("0 = Non-heavy rainfall")
print("1 = Heavy rainfall")

print("\nTarget counts:")
print(target_counts.to_string())

print("\nTarget percentages:")
print(
    (df["heavy_rainfall"].value_counts(normalize=True) * 100)
    .sort_index()
    .round(3)
    .to_string()
)

heavy_days = int(df["heavy_rainfall"].sum())
total_days = len(df)

print("\nTotal heavy rainfall location-days:", heavy_days)
print("Total non-heavy rainfall location-days:", total_days - heavy_days)

# ==========================================
# 5. LOCATION-WISE DISTRIBUTION
# ==========================================

print("\n--- LOCATION-WISE TARGET DISTRIBUTION ---")

location_summary = df.groupby("location").agg(
    total_records=("heavy_rainfall", "count"),
    heavy_days=("heavy_rainfall", "sum"),
    maximum_rainfall=("precipitation_sum", "max"),
    average_rainfall=("precipitation_sum", "mean")
)

location_summary["heavy_day_percentage"] = (
    location_summary["heavy_days"]
    / location_summary["total_records"]
    * 100
).round(3)

print(location_summary.to_string())

# ==========================================
# 6. YEAR-WISE HEAVY RAINFALL DISTRIBUTION
# ==========================================

print("\n--- YEAR-WISE HEAVY RAINFALL DAYS ---")

df["year"] = df["time"].dt.year

yearly_summary = df.groupby(
    ["location", "year"]
)["heavy_rainfall"].sum().unstack(fill_value=0)

print(yearly_summary.to_string())

# ==========================================
# 7. IDENTIFY HEAVY RAINFALL RECORDS
# ==========================================

print("\n--- HEAVY RAINFALL RECORDS ---")

heavy_events = df[df["heavy_rainfall"] == 1].copy()

heavy_events = heavy_events.sort_values(
    ["location", "time"]
)

print("Total heavy rainfall records:", len(heavy_events))

if not heavy_events.empty:
    print(
        heavy_events[
            ["time", "location", "precipitation_sum"]
        ].to_string(index=False)
    )
else:
    print("No heavy rainfall records found.")

# ==========================================
# 8. SAVE LABELED DATASET
# ==========================================

df = df.drop(columns=["year"])

df.to_csv(output_file, index=False)

print("\n==========================================")
print(" TARGET CREATION COMPLETED")
print("==========================================")

print("Total records:", len(df))
print("Locations:", df["location"].nunique())
print("Heavy rainfall records:", heavy_days)
print("Threshold:", HEAVY_RAINFALL_THRESHOLD, "mm")

print("\nSaved at:")
print(output_file)

print("\nTerraWatch target generation successful!")
