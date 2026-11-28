
import requests
import pandas as pd
from pathlib import Path
import time

# Project paths
project_root = Path(__file__).resolve().parents[3]

output_dir = project_root / "ml" / "data" / "raw"
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "andhra_pradesh_weather_15_locations.csv"

# 15 geographical sampling points
locations = [
    {"name": "Amaravati", "lat": 16.5131, "lon": 80.5160},
    {"name": "Visakhapatnam", "lat": 17.6868, "lon": 83.2185},
    {"name": "Kurnool", "lat": 15.8281, "lon": 78.0373},
    {"name": "Srikakulam", "lat": 18.2969, "lon": 83.8968},
    {"name": "Vizianagaram", "lat": 18.1067, "lon": 83.3956},
    {"name": "Kakinada", "lat": 16.9891, "lon": 82.2475},
    {"name": "Rajamahendravaram", "lat": 17.0005, "lon": 81.8040},
    {"name": "Eluru", "lat": 16.7107, "lon": 81.0952},
    {"name": "Machilipatnam", "lat": 16.1875, "lon": 81.1389},
    {"name": "Guntur", "lat": 16.3067, "lon": 80.4365},
    {"name": "Ongole", "lat": 15.5057, "lon": 80.0499},
    {"name": "Nellore", "lat": 14.4426, "lon": 79.9865},
    {"name": "Tirupati", "lat": 13.6288, "lon": 79.4192},
    {"name": "Kadapa", "lat": 14.4673, "lon": 78.8242},
    {"name": "Anantapur", "lat": 14.6819, "lon": 77.6006}
]

# API configuration
url = "https://archive-api.open-meteo.com/v1/archive"

daily_variables = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "relative_humidity_2m_mean",
    "wind_speed_10m_max"
]

all_data = []

start_date = "2015-01-01"
end_date = "2025-12-31"
batch_size = 5

print("TERRAWATCH: 15 LOCATION DATA INGESTION")
print("Historical period:", start_date, "to", end_date)

# Fetch data in batches
for start in range(0, len(locations), batch_size):

    batch = locations[start:start + batch_size]

    print(f"\nFetching batch {start + 1} to {start + len(batch)}")

    params = {
        "latitude": ",".join(str(x["lat"]) for x in batch),
        "longitude": ",".join(str(x["lon"]) for x in batch),
        "start_date": start_date,
        "end_date": end_date,
        "daily": ",".join(daily_variables),
        "timezone": "Asia/Kolkata"
    }

    try:
        response = requests.get(url, params=params, timeout=180)
        response.raise_for_status()

        payload = response.json()

        if isinstance(payload, dict):
            payload = [payload]

        if len(payload) != len(batch):
            raise ValueError("Unexpected number of API results.")

        for location, result in zip(batch, payload):

            daily = result["daily"]
            location_df = pd.DataFrame(daily)

            if location_df.empty:
                raise ValueError(f"No data for {location['name']}")

            location_df["latitude"] = result["latitude"]
            location_df["longitude"] = result["longitude"]

            location_df["requested_latitude"] = location["lat"]
            location_df["requested_longitude"] = location["lon"]

            location_df["location"] = location["name"]

            all_data.append(location_df)

            print(
                f"{location['name']}: "
                f"{len(location_df)} records collected"
            )

        time.sleep(1)

    except requests.exceptions.RequestException as error:
        raise RuntimeError(f"API error: {error}") from error

# Combine datasets
print("\nCombining all datasets...")

df = pd.concat(all_data, ignore_index=True)

df["time"] = pd.to_datetime(df["time"])

df = df.sort_values(
    ["location", "time"]
).reset_index(drop=True)

# Validate dataset
print("\nDATASET VALIDATION")

print("Number of locations:", df["location"].nunique())
print("Total records:", len(df))

print("\nRecords per location:")
print(df.groupby("location").size())

duplicates = df.duplicated(
    subset=["location", "time"]
).sum()

print("\nDuplicate records:", duplicates)

print("\nMissing values:")
print(df.isnull().sum())

if duplicates > 0:
    raise ValueError("Duplicate records found!")

if df["location"].nunique() != 15:
    raise ValueError("Expected 15 locations.")

# Save dataset
df.to_csv(output_file, index=False)

print("\nDATASET SAVED SUCCESSFULLY!")
print("Saved at:", output_file)
print("Final dataset shape:", df.shape)
print("\nTerraWatch ingestion completed!")
