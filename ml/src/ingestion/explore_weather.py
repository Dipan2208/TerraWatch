
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Locate dataset
project_root = Path(__file__).resolve().parents[3]

file_path = (
    project_root / "ml" / "data" / "raw"
    / "amaravati_weather_2015_2025.csv"
)

df = pd.read_csv(file_path)

# Convert date string into datetime
df["time"] = pd.to_datetime(df["time"])

# Extract date features
df["year"] = df["time"].dt.year
df["month"] = df["time"].dt.month

# Data validation
print("Duplicate dates:", df["time"].duplicated().sum())
print("Negative rainfall:", (df["precipitation_sum"] < 0).sum())
print("Missing dates:", df["time"].sort_values().diff().dt.days.gt(1).sum())

# Create output directory
output_dir = project_root / "ml" / "reports"
output_dir.mkdir(parents=True, exist_ok=True)

# 1. Daily rainfall trend
plt.figure(figsize=(12, 5))
plt.plot(df["time"], df["precipitation_sum"])
plt.title("Daily Rainfall — Amaravati (2015–2025)")
plt.xlabel("Date")
plt.ylabel("Rainfall (mm)")
plt.tight_layout()
plt.savefig(output_dir / "daily_rainfall.png")
plt.show()

# 2. Monthly average temperature
monthly_temp = df.groupby("month")[
    "temperature_2m_mean"
].mean()

plt.figure(figsize=(10, 5))
monthly_temp.plot(kind="line", marker="o")
plt.title("Average Temperature by Month")
plt.xlabel("Month")
plt.ylabel("Temperature (°C)")
plt.xticks(range(1, 13))
plt.tight_layout()
plt.savefig(output_dir / "monthly_temperature.png")
plt.show()

# 3. Average monthly rainfall
monthly_rain = df.groupby("month")[
    "precipitation_sum"
].mean()

plt.figure(figsize=(10, 5))
monthly_rain.plot(kind="bar")
plt.title("Average Daily Rainfall by Month")
plt.xlabel("Month")
plt.ylabel("Rainfall (mm/day)")
plt.tight_layout()
plt.savefig(output_dir / "monthly_rainfall.png")
plt.show()

# 4. Rainfall distribution
plt.figure(figsize=(10, 5))
plt.hist(df["precipitation_sum"], bins=50)
plt.title("Distribution of Daily Rainfall")
plt.xlabel("Rainfall (mm)")
plt.ylabel("Number of Days")
plt.tight_layout()
plt.savefig(output_dir / "rainfall_distribution.png")
plt.show()

print("\nEDA completed successfully!")
print("\n--- MONTHLY RAINFALL ANALYSIS ---")

rain_analysis = df.groupby("month").agg(
    average_rainfall=("precipitation_sum", "mean"),
    total_rainfall=("precipitation_sum", "sum"),
    rainy_days=("precipitation_sum", lambda x: (x > 0).sum()),
    total_days=("precipitation_sum", "count")
)

rain_analysis["rainy_day_percentage"] = (
    rain_analysis["rainy_days"] /
    rain_analysis["total_days"] * 100
)

print(rain_analysis.round(2).to_string())