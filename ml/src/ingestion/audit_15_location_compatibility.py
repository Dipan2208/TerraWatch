from fetch_live_weather import fetch_live_weather
import time
import requests
import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

project_root = Path(__file__).resolve().parents[3]

reports_dir = project_root / "ml" / "reports"
reports_dir.mkdir(parents=True, exist_ok=True)

daily_report = (
    reports_dir / "compatibility_15_location_daily.csv"
)

location_report = (
    reports_dir / "compatibility_15_location_summary.csv"
)

overall_report = (
    reports_dir / "compatibility_15_location_overall.csv"
)

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

TIMEZONE = "Asia/Kolkata"

HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
]

VARIABLE_MAPPING = {
    "precipitation_sum": "precipitation_sum",
    "temperature_2m_mean": "temperature_2m_mean",
    "relative_humidity_2m_mean": "relative_humidity_2m_mean",
    "wind_speed_10m_max": "wind_speed_10m_max",
}


LOCATIONS = [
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
    {"name": "Anantapur", "lat": 14.6819, "lon": 77.6006},
]


# Use approximately 92 days of historical observations.
today = datetime.now(ZoneInfo(TIMEZONE)).date()
end_date = today - timedelta(days=1)
start_date = end_date - timedelta(days=91)

START_DATE = start_date.isoformat()
END_DATE = end_date.isoformat()

# ==========================================
# 2. FETCH FORECAST API HOURLY DATA
# ==========================================

def fetch_forecast_daily(location):

    daily = fetch_live_weather(
        latitude=location["lat"],
        longitude=location["lon"],
        past_days=92,
        timeout=180,
    )

    # Restrict results to the exact audit date range.
    daily = daily[
        (daily["time"].dt.date >= start_date)
        & (daily["time"].dt.date <= end_date)
    ].copy()

    if daily.empty:
        raise ValueError(
            f"No complete forecast records for {location['name']}."
        )

    return daily.reset_index(drop=True), daily.attrs


# ==========================================
# 3. FETCH ARCHIVE API DAILY DATA
# ==========================================

def fetch_archive_daily(location):

    params = {
        "latitude": location["lat"],
        "longitude": location["lon"],
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": ",".join(VARIABLE_MAPPING.keys()),
        "timezone": TIMEZONE,
    }

    response = requests.get(
        ARCHIVE_URL,
        params=params,
        timeout=180,
    )

    response.raise_for_status()

    payload = response.json()

    daily = pd.DataFrame(payload["daily"])

    daily["time"] = pd.to_datetime(
        daily["time"]
    )

    return daily, payload


# ==========================================
# 4. METRIC CALCULATION
# ==========================================

def calculate_metrics(group, variable):

    forecast_col = f"{variable}_forecast"
    archive_col = f"{variable}_archive"

    forecast = group[forecast_col].to_numpy(dtype=float)
    archive = group[archive_col].to_numpy(dtype=float)

    valid = np.isfinite(forecast) & np.isfinite(archive)

    forecast = forecast[valid]
    archive = archive[valid]

    if len(forecast) == 0:
        return {
            "valid_days": 0,
            "exact_matches": 0,
            "exact_match_percentage": np.nan,
            "mae": np.nan,
            "rmse": np.nan,
            "bias": np.nan,
            "correlation": np.nan,
        }

    difference = forecast - archive

    exact_matches = np.isclose(
        forecast,
        archive,
        rtol=0,
        atol=1e-10,
    ).sum()

    correlation = np.nan

    if len(forecast) >= 2:
        if np.std(forecast) > 0 and np.std(archive) > 0:
            correlation = np.corrcoef(
                forecast, archive
            )[0, 1]

    return {
        "valid_days": len(forecast),
        "exact_matches": int(exact_matches),
        "exact_match_percentage": (
            exact_matches / len(forecast) * 100
        ),
        "mae": np.mean(np.abs(difference)),
        "rmse": np.sqrt(np.mean(difference ** 2)),
        "bias": np.mean(difference),
        "correlation": correlation,
    }


# ==========================================
# 5. MAIN AUDIT
# ==========================================

print("=" * 65)
print("TERRAWATCH 15-LOCATION SOURCE COMPATIBILITY AUDIT")
print("=" * 65)

print("Audit period:", START_DATE, "to", END_DATE)
print("Locations:", len(LOCATIONS))
print("Forecast source:", FORECAST_URL)
print("Archive source:", ARCHIVE_URL)

daily_results = []
location_results = []

for index, location in enumerate(LOCATIONS, start=1):

    name = location["name"]

    print("\n" + "-" * 55)
    print(f"LOCATION {index}/{len(LOCATIONS)}: {name}")
    print("-" * 55)

    try:
        forecast_df, forecast_metadata = fetch_forecast_daily(
            location
        )

        archive_df, archive_metadata = fetch_archive_daily(
            location
        )

        merged = forecast_df.merge(
            archive_df,
            on="time",
            how="inner",
            suffixes=("_forecast", "_archive"),
        )

        print("Forecast complete days:", len(forecast_df))
        print("Archive days:", len(archive_df))
        print("Common days:", len(merged))

        if merged.empty:
            print("WARNING: No common dates. Skipping location.")
            continue

        for variable in VARIABLE_MAPPING:

            metrics = calculate_metrics(
                merged,
                variable,
            )

            result = {
                "location": name,
                "variable": variable,
                **metrics,
            }

            location_results.append(result)

            print(
                f"{variable}: "
                f"MAE={metrics['mae']:.4f}, "
                f"RMSE={metrics['rmse']:.4f}, "
                f"Bias={metrics['bias']:.4f}, "
                f"Correlation={metrics['correlation']:.4f}"
            )

        # Preserve daily paired values for later analysis.
        for _, row in merged.iterrows():

            record = {
                "location": name,
                "time": row["time"],
            }

            for variable in VARIABLE_MAPPING:

                record[f"{variable}_forecast"] = row[
                    f"{variable}_forecast"
                ]

                record[f"{variable}_archive"] = row[
                    f"{variable}_archive"
                ]

                record[f"{variable}_difference"] = (
                    row[f"{variable}_forecast"]
                    - row[f"{variable}_archive"]
                )

            daily_results.append(record)

        print("Location audit completed successfully.")

    except Exception as error:

        print(f"ERROR for {name}: {error}")

    time.sleep(0.5)


# ==========================================
# 6. SAVE DAILY AND LOCATION REPORTS
# ==========================================

daily_df = pd.DataFrame(daily_results)
location_df = pd.DataFrame(location_results)

if daily_df.empty or location_df.empty:
    raise RuntimeError(
        "Audit produced no usable results. Check API errors."
    )

daily_df.to_csv(daily_report, index=False)
location_df.to_csv(location_report, index=False)


# ==========================================
# 7. POOLED OVERALL METRICS
# ==========================================

overall_results = []

for variable in VARIABLE_MAPPING:

    forecast_col = f"{variable}_forecast"
    archive_col = f"{variable}_archive"

    forecast = daily_df[forecast_col].to_numpy(dtype=float)
    archive = daily_df[archive_col].to_numpy(dtype=float)

    valid = np.isfinite(forecast) & np.isfinite(archive)

    forecast = forecast[valid]
    archive = archive[valid]

    difference = forecast - archive

    exact_matches = np.isclose(
        forecast,
        archive,
        rtol=0,
        atol=1e-10,
    ).sum()

    correlation = np.nan

    if len(forecast) >= 2:
        if np.std(forecast) > 0 and np.std(archive) > 0:
            correlation = np.corrcoef(
                forecast, archive
            )[0, 1]

    overall_results.append({
        "variable": variable,
        "locations": daily_df["location"].nunique(),
        "valid_location_days": len(forecast),
        "exact_matches": int(exact_matches),
        "exact_match_percentage": (
            exact_matches / len(forecast) * 100
        ),
        "mae": np.mean(np.abs(difference)),
        "rmse": np.sqrt(np.mean(difference ** 2)),
        "bias": np.mean(difference),
        "correlation": correlation,
    })

overall_df = pd.DataFrame(overall_results)

overall_df.to_csv(overall_report, index=False)


# ==========================================
# 8. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 65)
print("15-LOCATION AUDIT SUMMARY")
print("=" * 65)

print("\nLocations successfully audited:")
print(daily_df["location"].nunique(), "/", len(LOCATIONS))

print("\nCommon daily records:")
print(len(daily_df))

print("\nOVERALL VARIABLE METRICS")
print(
    overall_df[
        [
            "variable",
            "valid_location_days",
            "exact_match_percentage",
            "mae",
            "rmse",
            "bias",
            "correlation",
        ]
    ].to_string(index=False)
)

print("\nLOCATION-LEVEL SUMMARY")
print(
    location_df[
        [
            "location",
            "variable",
            "valid_days",
            "mae",
            "rmse",
            "bias",
            "correlation",
        ]
    ].to_string(index=False)
)

print("\nReports saved:")
print(daily_report)
print(location_report)
print(overall_report)

print("\n========== AUDIT COMPLETE ==========")
