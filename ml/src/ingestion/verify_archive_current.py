
import requests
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
    / "reports"
    / "archive_current_verification.csv"
)

# ==========================================
# 2. ORIGINAL AMARAVATI DATA
# ==========================================

location = "Amaravati"
latitude = 16.5131
longitude = 80.5160

variables = [
    "precipitation_sum",
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "wind_speed_10m_max",
]

training_df = pd.read_csv(input_file)

training_df["time"] = pd.to_datetime(training_df["time"])

training_df = training_df[
    training_df["location"] == location
].copy()

training_df["time"] = training_df["time"].dt.normalize()

# Use the same comparison period as the previous experiment
start_date = "2022-11-24"
end_date = "2025-12-31"

training_df = training_df[
    (training_df["time"] >= start_date)
    & (training_df["time"] <= end_date)
].copy()

# ==========================================
# 3. FETCH ORIGINAL ARCHIVE ENDPOINT
# ==========================================

url = "https://archive-api.open-meteo.com/v1/archive"

params = {
    "latitude": latitude,
    "longitude": longitude,
    "start_date": start_date,
    "end_date": end_date,
    "daily": ",".join(variables),
    "timezone": "Asia/Kolkata",
}

print("=" * 55)
print("TERRAWATCH ARCHIVE API VERIFICATION")
print("=" * 55)

print("\nRequesting current Archive API data...")

response = requests.get(
    url,
    params=params,
    timeout=180
)

response.raise_for_status()

result = response.json()

print("\nAPI response metadata:")

for key in [
    "latitude",
    "longitude",
    "elevation",
    "timezone",
    "timezone_abbreviation",
    "utc_offset_seconds",
]:
    print(f"{key}: {result.get(key)}")

archive_df = pd.DataFrame(result["daily"])

archive_df["time"] = pd.to_datetime(
    archive_df["time"]
).dt.normalize()

# ==========================================
# 4. COMPARE DATASETS
# ==========================================

merged = training_df.merge(
    archive_df,
    on="time",
    how="inner",
    suffixes=("_training", "_archive"),
)

print("\nTraining records:", len(training_df))
print("Archive records:", len(archive_df))
print("Common dates:", len(merged))

if merged.empty:
    raise ValueError("No common dates found.")

results = []

print("\n========== VARIABLE COMPARISON ==========")

for variable in variables:

    original = merged[f"{variable}_training"].to_numpy(
        dtype=float
    )

    current = merged[f"{variable}_archive"].to_numpy(
        dtype=float
    )

    valid = np.isfinite(original) & np.isfinite(current)

    original = original[valid]
    current = current[valid]

    difference = current - original

    exact_matches = np.isclose(
        original,
        current,
        rtol=0,
        atol=1e-10,
    ).sum()

    mae = np.mean(np.abs(difference))
    rmse = np.sqrt(np.mean(difference ** 2))
    bias = np.mean(difference)

    print(f"\n{variable}")
    print(f"Exact matches: {exact_matches}/{len(original)}")
    print(f"MAE: {mae:.8f}")
    print(f"RMSE: {rmse:.8f}")
    print(f"Bias: {bias:.8f}")

    results.append({
        "variable": variable,
        "valid_days": len(original),
        "exact_matches": exact_matches,
        "exact_match_percentage": (
            exact_matches / len(original) * 100
        ),
        "mae": mae,
        "rmse": rmse,
        "bias": bias,
    })

# ==========================================
# 5. SAVE REPORT
# ==========================================

report_df = pd.DataFrame(results)

output_file.parent.mkdir(
    parents=True,
    exist_ok=True
)

report_df.to_csv(output_file, index=False)

print("\nReport saved:", output_file)

print("\n========== VERIFICATION COMPLETE ==========")
