import json

import requests
import pandas as pd
import numpy as np


API_URL = "https://api.open-meteo.com/v1/forecast"
MAX_RESPONSE_BYTES = 2 * 1024 * 1024  # 2 MB

TIMEZONE = "Asia/Kolkata"

HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
]


def fetch_live_weather(
    latitude: float,
    longitude: float,
    past_days: int = 32,
    timeout: int = 30,
) -> pd.DataFrame:
    """
    Fetch recent hourly weather data and aggregate it into
    daily records compatible with TerraWatch's feature builder.

    Daily output columns:
        time
        precipitation_sum
        temperature_2m_mean
        relative_humidity_2m_mean
        wind_speed_10m_max

    Only complete 24-hour days are returned.
    """

    # Validate coordinates.
    if not -90 <= latitude <= 90:
        raise ValueError("Latitude must be between -90 and 90.")

    if not -180 <= longitude <= 180:
        raise ValueError("Longitude must be between -180 and 180.")

    if not isinstance(past_days, int) or not 31 <= past_days <= 92:
        raise ValueError("past_days must be an integer between 31 and 92.")

    if timeout <= 0:
        raise ValueError("timeout must be greater than zero.")

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(HOURLY_VARIABLES),
        "past_days": past_days,
        "forecast_days": 0,
        "timezone": TIMEZONE,
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
    }

    print("Requesting recent weather data from Open-Meteo...")

    response = requests.get(
        API_URL,
        params=params,
        timeout=timeout,
        stream=True,
    )

    try:
        response.raise_for_status()

        # Reject oversized responses using the declared size, if available.
        content_length = response.headers.get("Content-Length")

        if content_length is not None:
            try:
                declared_size = int(content_length)
            except ValueError:
                raise ValueError("Invalid response Content-Length header.")

            if declared_size < 0:
                raise ValueError("Invalid response Content-Length header.")

            if declared_size > MAX_RESPONSE_BYTES:
                raise ValueError(
                    "Weather API response exceeds the 2 MB limit."
                )

        # Read incrementally so the limit is enforced even when
        # Content-Length is missing or inaccurate.
        response_chunks = []
        total_bytes = 0

        for chunk in response.iter_content(chunk_size=64 * 1024):
            if not chunk:
                continue

            total_bytes += len(chunk)

            if total_bytes > MAX_RESPONSE_BYTES:
                raise ValueError(
                    "Weather API response exceeds the 2 MB limit."
                )

            response_chunks.append(chunk)

        payload = json.loads(b"".join(response_chunks))
    finally:
        response.close()

    if payload.get("error"):
        raise RuntimeError(
            f"Open-Meteo API error: {payload.get('reason', 'Unknown error')}"
        )

    if "hourly" not in payload:
        raise ValueError("The API response does not contain hourly data.")

    hourly_data = payload["hourly"]

    required_keys = ["time"] + HOURLY_VARIABLES

    missing_keys = [
        key for key in required_keys
        if key not in hourly_data
    ]

    if missing_keys:
        raise ValueError(
            f"Missing variables in API response: {missing_keys}"
        )

    hourly_df = pd.DataFrame(hourly_data)

    if hourly_df.empty:
        raise ValueError("The API returned no hourly weather records.")
    # Open-Meteo already returns timestamps in the requested
    # Asia/Kolkata timezone. Parse them as local timestamps.
    hourly_df["time"] = pd.to_datetime(
        hourly_df["time"],
        errors="coerce",
    )

    if hourly_df["time"].isna().any():
        raise ValueError(
            "Invalid timestamps received from Open-Meteo."
        )
    # Normalize timestamps to Indian local calendar dates.
    hourly_df["time"] = hourly_df["time"].dt.normalize()
    # Convert all measurements to numeric values.
    for column in HOURLY_VARIABLES:
        hourly_df[column] = pd.to_numeric(
            hourly_df[column],
            errors="coerce",
        )

    # Aggregate hourly observations into daily measurements.
    daily_df = (
        hourly_df
        .groupby("time", as_index=False)
        .agg(
            precipitation_sum=("precipitation", "sum"),
            temperature_2m_mean=("temperature_2m", "mean"),
            relative_humidity_2m_mean=(
                "relative_humidity_2m",
                "mean",
            ),
            wind_speed_10m_max=("wind_speed_10m", "max"),
            temperature_hours=("temperature_2m", "count"),
            humidity_hours=("relative_humidity_2m", "count"),
            precipitation_hours=("precipitation", "count"),
            wind_hours=("wind_speed_10m", "count"),
        )
    )

    # Keep only days with 24 valid hourly values for every variable.
    complete_day_mask = (
        (daily_df["temperature_hours"] == 24)
        & (daily_df["humidity_hours"] == 24)
        & (daily_df["precipitation_hours"] == 24)
        & (daily_df["wind_hours"] == 24)
    )

    daily_df = daily_df.loc[complete_day_mask].copy()

    # Remove internal validation columns.
    daily_df = daily_df.drop(
        columns=[
            "temperature_hours",
            "humidity_hours",
            "precipitation_hours",
            "wind_hours",
        ]
    )

    daily_df = daily_df.sort_values("time").reset_index(drop=True)

    if daily_df.empty:
        raise ValueError(
            "No complete daily weather records were returned."
        )

    # Reject non-finite measurements.
    measurement_columns = [
        "precipitation_sum",
        "temperature_2m_mean",
        "relative_humidity_2m_mean",
        "wind_speed_10m_max",
    ]

    if not np.isfinite(
        daily_df[measurement_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Non-finite values found in daily weather data."
        )

    if (daily_df["precipitation_sum"] < 0).any():
        raise ValueError("Negative precipitation values found.")

    if (
        (daily_df["relative_humidity_2m_mean"] < 0)
        | (daily_df["relative_humidity_2m_mean"] > 100)
    ).any():
        raise ValueError("Relative humidity is outside the 0–100 range.")

    if (daily_df["wind_speed_10m_max"] < 0).any():
        raise ValueError("Negative wind speed values found.")

    # Retain source information for provenance and debugging.
    daily_df.attrs["source"] = "Open-Meteo Forecast API"
    daily_df.attrs["latitude"] = latitude
    daily_df.attrs["longitude"] = longitude
    daily_df.attrs["timezone"] = TIMEZONE
    daily_df.attrs["weather_model_selection"] = "Automatic best match"
    daily_df.attrs["aggregation"] = (
        "Hourly precipitation=sum, temperature=mean, "
        "humidity=mean, wind speed=max"
    )
    daily_df.attrs["api_elevation"] = payload.get("elevation")

    print("Weather data successfully fetched and aggregated.")
    print(f"Complete daily records: {len(daily_df)}")
    print(f"First complete date: {daily_df['time'].min().date()}")
    print(f"Last complete date: {daily_df['time'].max().date()}")

    return daily_df
