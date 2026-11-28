
import pandas as pd
from pathlib import Path

# Locate project root
project_root = Path(__file__).resolve().parents[3]

# Load raw weather dataset
input_file = (
    project_root / "ml" / "data" / "raw"
    / "amaravati_weather_2015_2025.csv"
)

df = pd.read_csv(input_file)

# Convert date column
df["time"] = pd.to_datetime(df["time"])

# Ensure chronological order
df = df.sort_values("time").reset_index(drop=True)

# --------------------------------
# 1. Previous rainfall features
# --------------------------------

df["rainfall_previous_day"] = (
    df["precipitation_sum"].shift(1)
)

df["rainfall_previous_3_days"] = (
    df["precipitation_sum"].shift(1).rolling(3).sum()
)

df["rainfall_previous_7_days"] = (
    df["precipitation_sum"].shift(1).rolling(7).sum()
)

# --------------------------------
# 2. Previous temperature features
# --------------------------------

df["temperature_previous_day"] = (
    df["temperature_2m_mean"].shift(1)
)

df["temperature_previous_3_day_avg"] = (
    df["temperature_2m_mean"].shift(1).rolling(3).mean()
)

# --------------------------------
# 3. Previous humidity and wind
# --------------------------------

df["humidity_previous_day"] = (
    df["relative_humidity_2m_mean"].shift(1)
)

df["wind_previous_day"] = (
    df["wind_speed_10m_max"].shift(1)
)

# --------------------------------
# 4. Calendar features
# --------------------------------

df["month"] = df["time"].dt.month
df["day_of_year"] = df["time"].dt.day_of_year

# Remove rows without sufficient previous history
df = df.dropna().reset_index(drop=True)

# Save processed dataset
output_dir = project_root / "ml" / "data" / "processed"
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "amaravati_features.csv"

df.to_csv(output_file, index=False)

print("\n--- FEATURE ENGINEERING COMPLETED ---")
print("Total records:", len(df))
print("\nFeatures created:")
print(df.columns.tolist())

print("\nFirst five records:")
print(df.head())

print("\nSaved at:", output_file)
