
import requests
import pandas as pd
from pathlib import Path

# 1. Location configuration
LOCATION = "Amaravati"
LATITUDE = 16.5131
LONGITUDE = 80.5160

# 2. Historical period
START_DATE = "2015-01-01"
END_DATE = "2025-12-31"

# 3. Open-Meteo API endpoint
API_URL = "https://archive-api.open-meteo.com/v1/archive"

# 4. API request parameters
params = {
    "latitude": LATITUDE,
    "longitude": LONGITUDE,
    "start_date": START_DATE,
    "end_date": END_DATE,
    "daily": [
        "temperature_2m_mean",
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum",
        "relative_humidity_2m_mean",
        "wind_speed_10m_max"
    ],
    "timezone": "Asia/Kolkata"
}

# 5. Send request
print("Fetching historical weather data...")

response = requests.get(API_URL, params=params, timeout=60)

# 6. Check whether request succeeded
response.raise_for_status()

# 7. Convert JSON response into Python dictionary
weather_data = response.json()

# 8. Extract daily weather information
daily_data = weather_data["daily"]

# 9. Convert into Pandas DataFrame
df = pd.DataFrame(daily_data)

# 10. Add location information
df["location"] = LOCATION
df["latitude"] = LATITUDE
df["longitude"] = LONGITUDE

# 11. Create output directory
project_root = Path(__file__).resolve().parents[3]
output_dir = project_root / "ml" / "data" / "raw"
output_dir.mkdir(parents=True, exist_ok=True)

# 12. Save original API response as CSV
output_file = output_dir / "amaravati_weather_2015_2025.csv"

df.to_csv(output_file, index=False)

# 13. Display results
print("\nData collection successful!")
print("Total records:", len(df))
print("Columns:", list(df.columns))
print("Saved at:", output_file)

print("\nFirst five records:")
print(df.head())
