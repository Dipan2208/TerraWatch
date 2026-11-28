
import pandas as pd
from pathlib import Path

# --------------------------------
# 1. Load multi-location dataset
# --------------------------------

project_root = Path(__file__).resolve().parents[3]

input_file = (
    project_root / "ml" / "data" / "raw"
    / "andhra_pradesh_weather_15_locations.csv"
)

df = pd.read_csv(input_file)

df["time"] = pd.to_datetime(df["time"])

# Sort independently by location and date
df = df.sort_values(
    ["location", "time"]
).reset_index(drop=True)

# --------------------------------
# 2. Create historical features
# --------------------------------

grouped = df.groupby("location", sort=False)

# Previous-day rainfall
df["rainfall_previous_day"] = (
    grouped["precipitation_sum"].shift(1)
)

# Previous 3-day rainfall
df["rainfall_previous_3_days"] = (
    grouped["precipitation_sum"]
    .transform(lambda s: s.shift(1).rolling(3).sum())
)

# Previous 7-day rainfall
df["rainfall_previous_7_days"] = (
    grouped["precipitation_sum"]
    .transform(lambda s: s.shift(1).rolling(7).sum())
)

# --------------------------------
# 3. Temperature features
# --------------------------------

df["temperature_previous_day"] = (
    grouped["temperature_2m_mean"].shift(1)
)

df["temperature_previous_3_day_avg"] = (
    grouped["temperature_2m_mean"]
    .transform(lambda s: s.shift(1).rolling(3).mean())
)

# --------------------------------
# 4. Humidity and wind features
# --------------------------------

df["humidity_previous_day"] = (
    grouped["relative_humidity_2m_mean"].shift(1)
)

df["wind_previous_day"] = (
    grouped["wind_speed_10m_max"].shift(1)
)

# --------------------------------
# 5. Calendar features
# --------------------------------

df["month"] = df["time"].dt.month
df["day_of_year"] = df["time"].dt.day_of_year

# --------------------------------
# 6. Remove unavailable history
# --------------------------------

df = df.dropna().reset_index(drop=True)

# --------------------------------
# 7. Save processed dataset
# --------------------------------

output_dir = project_root / "ml" / "data" / "processed"
output_dir.mkdir(parents=True, exist_ok=True)

output_file = (
    project_root / "ml" / "data" / "processed"
    / "andhra_pradesh_features_15_locations.csv"
)

df.to_csv(output_file, index=False)

# --------------------------------
# 8. Validation
# --------------------------------

print("\n--- MULTI-LOCATION FEATURE ENGINEERING ---")

print("Total records:", len(df))

print("\nRecords per location:")
print(df.groupby("location").size())

print("\nMissing values:")
print(df.isnull().sum())

print("\nFirst five records:")
print(df.head().to_string(index=False))

print("\nSaved at:")
print(output_file)
