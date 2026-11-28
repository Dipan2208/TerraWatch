
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# 1. LOAD DATASET
# ==========================================

project_root = Path(__file__).resolve().parents[3]

input_file = (
    project_root / "ml" / "data" / "processed"
    / "andhra_pradesh_features_15_locations.csv"
)

df = pd.read_csv(input_file, parse_dates=["time"])

df = df.sort_values(
    ["location", "time"]
).reset_index(drop=True)

print("\n--- TERRAWATCH 15-LOCATION VALIDATION ---")

# ==========================================
# 2. BASIC DATA CHECKS
# ==========================================

print("\nTotal records:", len(df))
print("Unique locations:", df["location"].nunique())

print("\nRecords per location:")
print(df.groupby("location").size().to_string())

if df["location"].nunique() != 15:
    raise ValueError("Expected exactly 15 locations.")

# ==========================================
# 3. DUPLICATE CHECK
# ==========================================

duplicates = df.duplicated(
    subset=["location", "time"]
).sum()

print("\nDuplicate location-date records:", duplicates)

if duplicates > 0:
    raise ValueError("Duplicate records detected.")

# ==========================================
# 4. DATE CONTINUITY
# ==========================================

print("\n--- DATE CONTINUITY ---")

total_gaps = 0

for location, group in df.groupby("location"):

    dates = group["time"].sort_values()

    gaps = dates.diff().dropna()

    gap_count = (gaps != pd.Timedelta(days=1)).sum()

    total_gaps += gap_count

    print(f"{location}: {gap_count} date gaps")

if total_gaps > 0:
    raise ValueError("Date gaps detected.")

# ==========================================
# 5. RECORD COUNT CHECK
# ==========================================

print("\n--- RECORD COUNT CHECK ---")

for location, group in df.groupby("location"):

    count = len(group)

    print(f"{location}: {count} records")

    if count != 4011:
        raise ValueError(
            f"Unexpected record count for {location}"
        )

# ==========================================
# 6. FEATURE VALIDATION
# ==========================================

print("\n--- LOCATION FEATURE CHECK ---")

for location, group in df.groupby("location"):

    group = group.sort_values("time").reset_index(drop=True)

    rainfall = group["precipitation_sum"]
    temperature = group["temperature_2m_mean"]
    humidity = group["relative_humidity_2m_mean"]
    wind = group["wind_speed_10m_max"]

    checks = {
        "previous_day_rainfall": np.allclose(
            group["rainfall_previous_day"].iloc[1:],
            rainfall.shift(1).iloc[1:]
        ),

        "previous_3_day_rainfall": np.allclose(
            group["rainfall_previous_3_days"].iloc[3:],
            rainfall.shift(1).rolling(3).sum().iloc[3:]
        ),

        "previous_7_day_rainfall": np.allclose(
            group["rainfall_previous_7_days"].iloc[7:],
            rainfall.shift(1).rolling(7).sum().iloc[7:]
        ),

        "previous_day_temperature": np.allclose(
            group["temperature_previous_day"].iloc[1:],
            temperature.shift(1).iloc[1:]
        ),

        "previous_3_day_temperature": np.allclose(
            group["temperature_previous_3_day_avg"].iloc[3:],
            temperature.shift(1).rolling(3).mean().iloc[3:]
        ),

        "previous_day_humidity": np.allclose(
            group["humidity_previous_day"].iloc[1:],
            humidity.shift(1).iloc[1:]
        ),

        "previous_day_wind": np.allclose(
            group["wind_previous_day"].iloc[1:],
            wind.shift(1).iloc[1:]
        )
    }

    all_correct = all(checks.values())

    print(f"{location}: all features correct = {all_correct}")

    if not all_correct:
        print("Failed checks:", checks)
        raise ValueError(
            f"Feature validation failed for {location}"
        )

# ==========================================
# 7. MISSING VALUE CHECK
# ==========================================

print("\n--- MISSING VALUES ---")

missing = df.isnull().sum()

print(missing.to_string())

if missing.sum() > 0:
    raise ValueError("Missing values detected.")

# ==========================================
# 8. LOCATION SUMMARY
# ==========================================

print("\n--- LOCATION SUMMARY ---")

summary = df.groupby("location").agg(
    records=("time", "count"),
    first_date=("time", "min"),
    last_date=("time", "max"),
    average_rainfall=("precipitation_sum", "mean"),
    maximum_rainfall=("precipitation_sum", "max")
)

print(summary.to_string())

# ==========================================
# 9. FINAL RESULT
# ==========================================

print("\n==========================================")
print(" TERRAWATCH VALIDATION COMPLETED")
print("==========================================")

print("Locations validated:", df["location"].nunique())
print("Total records:", len(df))
print("Duplicate records:", duplicates)
print("Date gaps:", total_gaps)
print("Missing values:", int(missing.sum()))

print("\nAll 15 locations passed validation!")
