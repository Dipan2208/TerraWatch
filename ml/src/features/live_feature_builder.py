
from pathlib import Path

import numpy as np
import pandas as pd


# Weather columns required from Open-Meteo.
REQUIRED_WEATHER_COLUMNS = [
    "time",
    "precipitation_sum",
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "wind_speed_10m_max",
]

# Exact feature order used by the trained TerraWatch model.
MODEL_FEATURES = [
    "rainfall_previous_day",
    "rainfall_previous_3_days",
    "rainfall_previous_7_days",
    "rainfall_previous_14_days",
    "rainfall_previous_30_days",
    "rainfall_max_previous_7_days",
    "rainy_days_previous_7_days",
    "temperature_previous_day",
    "temperature_previous_3_day_avg",
    "temperature_change_previous_day",
    "humidity_previous_day",
    "humidity_previous_3_day_avg",
    "humidity_change_previous_day",
    "wind_previous_day",
    "wind_max_previous_7_days",
    "month",
    "day_of_year",
]


def build_live_features(
    weather_records: pd.DataFrame,
    issue_date: str,
) -> dict:
    """
    Build the 17 TerraWatch model features for one issue date.

    Only the 30 complete daily observations strictly before
    issue_date are used.

    The issue date supplies calendar features only.
    """

    if not isinstance(weather_records, pd.DataFrame):
        raise TypeError("weather_records must be a pandas DataFrame.")

    if weather_records.empty:
        raise ValueError("Weather records cannot be empty.")

    missing_columns = [
        column
        for column in REQUIRED_WEATHER_COLUMNS
        if column not in weather_records.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing weather columns: {missing_columns}"
        )

    df = weather_records[REQUIRED_WEATHER_COLUMNS].copy()

    # Parse and normalize dates.
    df["time"] = pd.to_datetime(
        df["time"],
        errors="raise",
    )

    if df["time"].dt.tz is not None:
        df["time"] = df["time"].dt.tz_localize(None)

    df["time"] = df["time"].dt.normalize()

    issue = pd.Timestamp(issue_date)

    if issue.tzinfo is not None:
        issue = issue.tz_localize(None)

    issue = issue.normalize()

    # Reject observations on or after the issue date.
    if (df["time"] >= issue).any():
        raise ValueError(
            "Weather records must be strictly earlier than issue_date."
        )

    # Select the exact 30-day historical window.
    start_date = issue - pd.Timedelta(days=30)
    expected_dates = pd.date_range(
        start=start_date,
        end=issue - pd.Timedelta(days=1),
        freq="D",
    )

    history = df[
        df["time"].between(start_date, issue - pd.Timedelta(days=1))
    ].copy()

    history = history.sort_values("time").reset_index(drop=True)

    # Check for duplicate dates.
    if history["time"].duplicated().any():
        raise ValueError(
            "Duplicate daily weather records found."
        )

    # Require all 30 consecutive dates.
    if not history["time"].reset_index(drop=True).equals(
        pd.Series(expected_dates, name="time")
    ):
        raise ValueError(
            "Exactly 30 consecutive historical days are required "
            "immediately before issue_date."
        )

    # Convert weather measurements to numeric values.
    weather_columns = [
        "precipitation_sum",
        "temperature_2m_mean",
        "relative_humidity_2m_mean",
        "wind_speed_10m_max",
    ]

    for column in weather_columns:
        history[column] = pd.to_numeric(
            history[column],
            errors="coerce",
        )

    if history[weather_columns].isnull().any().any():
        raise ValueError(
            "Missing or non-numeric weather observations found."
        )

    if not np.isfinite(
        history[weather_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Non-finite weather observations found."
        )

    # Extract historical measurements.
    rainfall = history["precipitation_sum"]
    temperature = history["temperature_2m_mean"]
    humidity = history["relative_humidity_2m_mean"]
    wind = history["wind_speed_10m_max"]

    # Rainfall features.
    rainfall_previous_day = float(rainfall.iloc[-1])

    rainfall_previous_3_days = float(
        rainfall.tail(3).sum()
    )

    rainfall_previous_7_days = float(
        rainfall.tail(7).sum()
    )

    rainfall_previous_14_days = float(
        rainfall.tail(14).sum()
    )

    rainfall_previous_30_days = float(
        rainfall.sum()
    )

    rainfall_max_previous_7_days = float(
        rainfall.tail(7).max()
    )

    rainy_days_previous_7_days = int(
        (rainfall.tail(7) > 0).sum()
    )

    # Temperature features.
    temperature_previous_day = float(
        temperature.iloc[-1]
    )

    temperature_previous_3_day_avg = float(
        temperature.tail(3).mean()
    )

    temperature_change_previous_day = (
        temperature_previous_day
        - temperature_previous_3_day_avg
    )

    # Humidity features.
    humidity_previous_day = float(
        humidity.iloc[-1]
    )

    humidity_previous_3_day_avg = float(
        humidity.tail(3).mean()
    )

    humidity_change_previous_day = (
        humidity_previous_day
        - humidity_previous_3_day_avg
    )

    # Wind features.
    wind_previous_day = float(
        wind.iloc[-1]
    )

    wind_max_previous_7_days = float(
        wind.tail(7).max()
    )

    # Calendar features for the issue date.
    features = {
        "rainfall_previous_day": rainfall_previous_day,
        "rainfall_previous_3_days": rainfall_previous_3_days,
        "rainfall_previous_7_days": rainfall_previous_7_days,
        "rainfall_previous_14_days": rainfall_previous_14_days,
        "rainfall_previous_30_days": rainfall_previous_30_days,
        "rainfall_max_previous_7_days": rainfall_max_previous_7_days,
        "rainy_days_previous_7_days": rainy_days_previous_7_days,
        "temperature_previous_day": temperature_previous_day,
        "temperature_previous_3_day_avg": temperature_previous_3_day_avg,
        "temperature_change_previous_day": temperature_change_previous_day,
        "humidity_previous_day": humidity_previous_day,
        "humidity_previous_3_day_avg": humidity_previous_3_day_avg,
        "humidity_change_previous_day": humidity_change_previous_day,
        "wind_previous_day": wind_previous_day,
        "wind_max_previous_7_days": wind_max_previous_7_days,
        "month": int(issue.month),
        "day_of_year": int(issue.dayofyear),
    }

    # Final model-input validation.
    if list(features.keys()) != MODEL_FEATURES:
        raise RuntimeError(
            "Generated feature order does not match model feature order."
        )

    if not np.isfinite(
        np.array(list(features.values()), dtype=float)
    ).all():
        raise ValueError(
            "Generated features contain non-finite values."
        )

    return features
