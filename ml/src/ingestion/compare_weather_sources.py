
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INGESTION_PATH = PROJECT_ROOT / "ml" / "src" / "ingestion"
REPORT_PATH = PROJECT_ROOT / "ml" / "reports"

if str(INGESTION_PATH) not in sys.path:
    sys.path.insert(0, str(INGESTION_PATH))

from fetch_live_weather import fetch_live_weather


# --------------------------------------------------
# LOCATION
# --------------------------------------------------

LOCATION_NAME = "Amaravati"

LATITUDE = 16.5131
LONGITUDE = 80.5160

TIMEZONE = "Asia/Kolkata"

ARCHIVE_API_URL = (
    "https://archive-api.open-meteo.com/v1/archive"
)

ARCHIVE_DAILY_VARIABLES = [
    "precipitation_sum",
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "wind_speed_10m_max",
]

COMPARE_COLUMNS = [
    "precipitation_sum",
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "wind_speed_10m_max",
]


# --------------------------------------------------
# FETCH ARCHIVE DATA
# --------------------------------------------------

def fetch_archive_weather(start_date, end_date):

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": start_date,
        "end_date": end_date,
        "daily": ",".join(ARCHIVE_DAILY_VARIABLES),
        "timezone": TIMEZONE,
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
    }

    print("\nRequesting Historical Archive data...")

    response = requests.get(
        ARCHIVE_API_URL,
        params=params,
        timeout=60,
    )

    response.raise_for_status()

    payload = response.json()

    if payload.get("error"):
        raise RuntimeError(
            payload.get("reason", "Archive API error")
        )

    if "daily" not in payload:
        raise ValueError(
            "Archive API response does not contain daily data."
        )

    archive_df = pd.DataFrame(payload["daily"])

    if archive_df.empty:
        raise ValueError(
            "Archive API returned no daily records."
        )

    archive_df["time"] = pd.to_datetime(
        archive_df["time"],
        errors="coerce",
    ).dt.normalize()

    for column in COMPARE_COLUMNS:
        archive_df[column] = pd.to_numeric(
            archive_df[column],
            errors="coerce",
        )

    print(
        f"Archive records received: {len(archive_df)}"
    )

    return archive_df


# --------------------------------------------------
# COMPARE SOURCES
# --------------------------------------------------

def compare_sources(live_df, archive_df):

    live = live_df[
        ["time"] + COMPARE_COLUMNS
    ].copy()

    archive = archive_df[
        ["time"] + COMPARE_COLUMNS
    ].copy()

    live = live.rename(
        columns={
            column: f"{column}_live"
            for column in COMPARE_COLUMNS
        }
    )

    archive = archive.rename(
        columns={
            column: f"{column}_archive"
            for column in COMPARE_COLUMNS
        }
    )

    comparison = pd.merge(
        live,
        archive,
        on="time",
        how="outer",
        indicator=True,
    )

    print("\n========== DATE COVERAGE ==========")

    print(
        "Live daily records:",
        len(live),
    )

    print(
        "Archive daily records:",
        len(archive),
    )

    print(
        "Common dates:",
        (comparison["_merge"] == "both").sum(),
    )

    print(
        "Live-only dates:",
        (comparison["_merge"] == "left_only").sum(),
    )

    print(
        "Archive-only dates:",
        (comparison["_merge"] == "right_only").sum(),
    )

    common = comparison[
        comparison["_merge"] == "both"
    ].copy()

    if common.empty:
        raise ValueError(
            "No overlapping dates were found between the two sources."
        )

    # Calculate differences only on common dates.
    metrics = []

    print("\n========== WEATHER SOURCE DIFFERENCES ==========")

    for column in COMPARE_COLUMNS:

        live_column = f"{column}_live"
        archive_column = f"{column}_archive"

        valid = common[
            [live_column, archive_column]
        ].dropna()

        if valid.empty:
            print(f"\n{column}: No comparable non-null values.")
            continue

        difference = (
            valid[live_column] - valid[archive_column]
        )

        absolute_difference = difference.abs()

        mae = float(absolute_difference.mean())

        rmse = float(
            np.sqrt((difference ** 2).mean())
        )

        bias = float(difference.mean())

        maximum_difference = float(
            absolute_difference.max()
        )

        metrics.append(
            {
                "variable": column,
                "unit": (
                    "mm" if column == "precipitation_sum"
                    else "C" if column == "temperature_2m_mean"
                    else "%" if column == "relative_humidity_2m_mean"
                    else "km/h"
                ),
                "valid_common_days": len(valid),
                "live_mean": float(valid[live_column].mean()),
                "archive_mean": float(valid[archive_column].mean()),
                "mean_absolute_error": mae,
                "root_mean_squared_error": rmse,
                "mean_bias_live_minus_archive": bias,
                "maximum_absolute_difference": maximum_difference,
            }
        )

        print(f"\n{column}")

        print(
            f"Comparable days: {len(valid)}"
        )

        print(
            f"Live mean: {valid[live_column].mean():.4f}"
        )

        print(
            f"Archive mean: {valid[archive_column].mean():.4f}"
        )

        print(
            f"Mean absolute error: {mae:.4f}"
        )

        print(
            f"Root mean squared error: {rmse:.4f}"
        )

        print(
            f"Mean bias (Live - Archive): {bias:.4f}"
        )

        print(
            f"Maximum absolute difference: {maximum_difference:.4f}"
        )

    metrics_df = pd.DataFrame(metrics)

    # Keep the detailed comparison for further inspection.
    REPORT_PATH.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison_file = (
        REPORT_PATH / "live_archive_daily_comparison.csv"
    )

    metrics_file = (
        REPORT_PATH / "live_archive_comparison_metrics.csv"
    )

    comparison.to_csv(
        comparison_file,
        index=False,
    )

    metrics_df.to_csv(
        metrics_file,
        index=False,
    )

    print("\n========== REPORTS SAVED ==========")

    print(comparison_file)
    print(metrics_file)

    return metrics_df


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print(
        "\n========== TERRAWATCH WEATHER SOURCE AUDIT =========="
    )

    print(f"Location: {LOCATION_NAME}")
    print(f"Coordinates: {LATITUDE}, {LONGITUDE}")

    # Fetch current live-source daily data.
    live_df = fetch_live_weather(
        latitude=LATITUDE,
        longitude=LONGITUDE,
        past_days=32,
    )

    start_date = live_df["time"].min().strftime("%Y-%m-%d")
    end_date = live_df["time"].max().strftime("%Y-%m-%d")

    print("\nComparison date range:")
    print(f"{start_date} to {end_date}")

    # Fetch the same date range from the Archive API.
    archive_df = fetch_archive_weather(
        start_date=start_date,
        end_date=end_date,
    )

    # Compare common dates.
    metrics = compare_sources(
        live_df=live_df,
        archive_df=archive_df,
    )

    print("\n========== AUDIT SUMMARY ==========")

    if metrics.empty:
        print("No valid variable comparisons were produced.")
    else:
        print(metrics.to_string(index=False))

    print(
        "\nWeather source comparison completed."
    )

    print(
        "This audit measures data differences; "
        "it does not establish forecast accuracy."
    )


if __name__ == "__main__":
    main()
