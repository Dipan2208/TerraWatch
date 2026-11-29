
from pathlib import Path

import numpy as np
import pandas as pd
import requests


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

RAW_DATA_FILE = (
    PROJECT_ROOT
    / "ml"
    / "data"
    / "raw"
    / "andhra_pradesh_weather_15_locations.csv"
)

REPORT_DIRECTORY = PROJECT_ROOT / "ml" / "reports"

API_URL = (
    "https://historical-forecast-api.open-meteo.com/v1/forecast"
)

LOCATION_NAME = "Amaravati"

LATITUDE = 16.5131
LONGITUDE = 80.5160

TIMEZONE = "Asia/Kolkata"

START_DATE = "2022-11-24"
END_DATE = "2025-12-31"


# ==================================================
# 2. WEATHER VARIABLES
# ==================================================

WEATHER_COLUMNS = [
    "precipitation_sum",
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "wind_speed_10m_max",
]


# ==================================================
# 3. LOAD ORIGINAL TRAINING WEATHER DATA
# ==================================================

def load_training_weather():

    print("\nLoading original training weather dataset...")

    if not RAW_DATA_FILE.exists():
        raise FileNotFoundError(
            f"Training weather file not found: {RAW_DATA_FILE}"
        )

    df = pd.read_csv(RAW_DATA_FILE)

    required_columns = [
        "location",
        "time",
        *WEATHER_COLUMNS,
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in training dataset: {missing}"
        )

    df = df[
        df["location"].str.casefold()
        == LOCATION_NAME.casefold()
    ].copy()

    if df.empty:
        raise ValueError(
            f"No training records found for {LOCATION_NAME}."
        )

    df["time"] = pd.to_datetime(
        df["time"],
        errors="coerce",
    ).dt.normalize()

    for column in WEATHER_COLUMNS:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    df = df[
        df["time"].between(
            pd.Timestamp(START_DATE),
            pd.Timestamp(END_DATE),
        )
    ].copy()

    if df["time"].duplicated().any():
        raise ValueError(
            "Duplicate dates found in original training data."
        )

    df = df.sort_values("time").reset_index(drop=True)

    print(f"Location: {LOCATION_NAME}")
    print(f"Training records: {len(df)}")

    if not df.empty:
        print(f"First date: {df['time'].min().date()}")
        print(f"Last date: {df['time'].max().date()}")

    return df


# ==================================================
# 4. FETCH HISTORICAL FORECAST DATA
# ==================================================

def fetch_historical_forecast():

    print("\nRequesting Historical Forecast API data...")

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": ",".join(WEATHER_COLUMNS),
        "timezone": TIMEZONE,
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
    }

    response = requests.get(
        API_URL,
        params=params,
        timeout=120,
    )

    response.raise_for_status()

    payload = response.json()

    if payload.get("error"):
        raise RuntimeError(
            payload.get("reason", "Historical Forecast API error")
        )

    if "daily" not in payload:
        raise ValueError(
            "Historical Forecast API did not return daily data."
        )

    forecast_df = pd.DataFrame(payload["daily"])

    if forecast_df.empty:
        raise ValueError(
            "Historical Forecast API returned no records."
        )

    required_columns = [
        "time",
        *WEATHER_COLUMNS,
    ]

    missing = [
        column
        for column in required_columns
        if column not in forecast_df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing API variables: {missing}"
        )

    forecast_df["time"] = pd.to_datetime(
        forecast_df["time"],
        errors="coerce",
    ).dt.normalize()

    for column in WEATHER_COLUMNS:
        forecast_df[column] = pd.to_numeric(
            forecast_df[column],
            errors="coerce",
        )

    if forecast_df["time"].isna().any():
        raise ValueError(
            "Invalid dates found in Historical Forecast response."
        )

    if forecast_df["time"].duplicated().any():
        raise ValueError(
            "Duplicate dates found in Historical Forecast response."
        )

    forecast_df = forecast_df.sort_values(
        "time"
    ).reset_index(drop=True)

    print(
        f"Historical Forecast records received: {len(forecast_df)}"
    )

    if not forecast_df.empty:
        print(
            f"First date: {forecast_df['time'].min().date()}"
        )
        print(
            f"Last date: {forecast_df['time'].max().date()}"
        )

    return forecast_df


# ==================================================
# 5. COMPARE COVERAGE
# ==================================================

def compare_coverage(training_df, forecast_df):

    training_dates = set(training_df["time"])
    forecast_dates = set(forecast_df["time"])

    common_dates = training_dates.intersection(
        forecast_dates
    )

    training_only = training_dates - forecast_dates
    forecast_only = forecast_dates - training_dates

    print("\n========== DATE COVERAGE ==========")

    print(f"Training dates: {len(training_dates)}")
    print(f"Historical Forecast dates: {len(forecast_dates)}")
    print(f"Common dates: {len(common_dates)}")
    print(f"Training-only dates: {len(training_only)}")
    print(f"Forecast-only dates: {len(forecast_only)}")

    return common_dates


# ==================================================
# 6. CALCULATE COMPARISON METRICS
# ==================================================

def calculate_metrics(training_df, forecast_df):

    training = training_df[
        ["time", *WEATHER_COLUMNS]
    ].copy()

    forecast = forecast_df[
        ["time", *WEATHER_COLUMNS]
    ].copy()

    training = training.rename(
        columns={
            column: f"{column}_training"
            for column in WEATHER_COLUMNS
        }
    )

    forecast = forecast.rename(
        columns={
            column: f"{column}_forecast"
            for column in WEATHER_COLUMNS
        }
    )

    comparison = pd.merge(
        training,
        forecast,
        on="time",
        how="outer",
        indicator=True,
    )

    common = comparison[
        comparison["_merge"] == "both"
    ].copy()

    metrics = []

    print("\n========== HISTORICAL FORECAST COMPARISON ==========")

    for column in WEATHER_COLUMNS:

        training_column = f"{column}_training"
        forecast_column = f"{column}_forecast"

        valid = common[
            [training_column, forecast_column]
        ].dropna()

        if valid.empty:
            print(f"\n{column}: No comparable values.")
            continue

        difference = (
            valid[forecast_column]
            - valid[training_column]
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
                "valid_common_days": len(valid),
                "training_mean": float(
                    valid[training_column].mean()
                ),
                "historical_forecast_mean": float(
                    valid[forecast_column].mean()
                ),
                "mean_absolute_error": mae,
                "root_mean_squared_error": rmse,
                "mean_bias_forecast_minus_training": bias,
                "maximum_absolute_difference": maximum_difference,
            }
        )

        print(f"\n{column}")

        print(
            f"Comparable days: {len(valid)}"
        )

        print(
            f"Training mean: {valid[training_column].mean():.4f}"
        )

        print(
            f"Historical Forecast mean: "
            f"{valid[forecast_column].mean():.4f}"
        )

        print(f"MAE: {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"Bias: {bias:.4f}")
        print(
            f"Maximum absolute difference: "
            f"{maximum_difference:.4f}"
        )

    metrics_df = pd.DataFrame(metrics)

    return comparison, metrics_df


# ==================================================
# 7. SAVE REPORTS
# ==================================================

def save_reports(comparison, metrics):

    REPORT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison_file = (
        REPORT_DIRECTORY
        / "historical_forecast_daily_comparison.csv"
    )

    metrics_file = (
        REPORT_DIRECTORY
        / "historical_forecast_comparison_metrics.csv"
    )

    comparison.to_csv(
        comparison_file,
        index=False,
    )

    metrics.to_csv(
        metrics_file,
        index=False,
    )

    print("\n========== REPORTS SAVED ==========")

    print(comparison_file)
    print(metrics_file)


# ==================================================
# 8. MAIN
# ==================================================

def main():

    print(
        "\n========== TERRAWATCH HISTORICAL FORECAST AUDIT =========="
    )

    print(f"Location: {LOCATION_NAME}")
    print(f"Coordinates: {LATITUDE}, {LONGITUDE}")
    print(f"Start date: {START_DATE}")
    print(f"End date: {END_DATE}")

    training_df = load_training_weather()

    forecast_df = fetch_historical_forecast()

    compare_coverage(
        training_df,
        forecast_df,
    )

    comparison, metrics = calculate_metrics(
        training_df,
        forecast_df,
    )

    save_reports(
        comparison,
        metrics,
    )

    print("\n========== AUDIT SUMMARY ==========")

    if metrics.empty:
        print("No valid comparisons were generated.")
    else:
        print(
            metrics.to_string(index=False)
        )

    print(
        "\nHistorical Forecast comparison completed."
    )

    print(
        "This experiment evaluates data compatibility, "
        "not rainfall prediction accuracy."
    )


if __name__ == "__main__":
    main()
