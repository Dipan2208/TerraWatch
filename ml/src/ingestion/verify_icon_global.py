
from pathlib import Path

import pandas as pd
import numpy as np
import requests


ROOT = Path(__file__).resolve().parents[3]

RAW_FILE = (
    ROOT / "ml" / "data" / "raw"
    / "andhra_pradesh_weather_15_locations.csv"
)

REPORT_DIR = ROOT / "ml" / "reports"

URL = (
    "https://historical-forecast-api.open-meteo.com/v1/forecast"
)

VARIABLES = [
    "precipitation_sum",
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "wind_speed_10m_max",
]

PARAMS = {
    "latitude": 16.5131,
    "longitude": 80.5160,
    "start_date": "2022-11-24",
    "end_date": "2025-12-31",
    "daily": ",".join(VARIABLES),
    "timezone": "Asia/Kolkata",
    "temperature_unit": "celsius",
    "wind_speed_unit": "kmh",
    "precipitation_unit": "mm",
    "models": "icon_global",
}


def main():

    print("\n========== ICON GLOBAL VERIFICATION ==========")

    training = pd.read_csv(RAW_FILE)

    training = training[
        training["location"].str.casefold() == "amaravati"
    ].copy()

    training["time"] = pd.to_datetime(
        training["time"]
    ).dt.normalize()

    for column in VARIABLES:
        training[column] = pd.to_numeric(
            training[column],
            errors="coerce",
        )

    print("Requesting explicit ICON Global data...")

    response = requests.get(
        URL,
        params=PARAMS,
        timeout=120,
    )

    response.raise_for_status()

    payload = response.json()

    if payload.get("error"):
        raise RuntimeError(
            payload.get("reason", "API request failed")
        )

    if "daily" not in payload:
        raise ValueError("Daily data missing from API response.")

    print("\nAPI response metadata:")

    for key in [
        "latitude",
        "longitude",
        "elevation",
        "timezone",
        "timezone_abbreviation",
        "utc_offset_seconds",
        "generationtime_ms",
    ]:
        print(f"{key}: {payload.get(key)}")

    forecast = pd.DataFrame(payload["daily"])

    forecast["time"] = pd.to_datetime(
        forecast["time"]
    ).dt.normalize()

    for column in VARIABLES:
        forecast[column] = pd.to_numeric(
            forecast[column],
            errors="coerce",
        )

    merged = training.merge(
        forecast,
        on="time",
        how="inner",
        suffixes=("_training", "_icon"),
        validate="one_to_one",
    )

    print("\nCommon dates:", len(merged))

    results = []

    for column in VARIABLES:

        left = merged[f"{column}_training"]
        right = merged[f"{column}_icon"]

        valid = pd.concat(
            [left, right],
            axis=1,
        ).dropna()

        difference = (
            valid.iloc[:, 1] - valid.iloc[:, 0]
        )

        mae = float(difference.abs().mean())
        rmse = float(np.sqrt((difference ** 2).mean()))
        bias = float(difference.mean())
        exact_matches = int(
            np.isclose(
                valid.iloc[:, 0],
                valid.iloc[:, 1],
                rtol=0,
                atol=1e-10,
            ).sum()
        )

        results.append({
            "variable": column,
            "valid_days": len(valid),
            "exact_matches": exact_matches,
            "MAE": mae,
            "RMSE": rmse,
            "bias": bias,
        })

        print(f"\n{column}")
        print(f"Exact matches: {exact_matches}/{len(valid)}")
        print(f"MAE: {mae:.8f}")
        print(f"RMSE: {rmse:.8f}")
        print(f"Bias: {bias:.8f}")

    results_df = pd.DataFrame(results)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = REPORT_DIR / "icon_global_verification.csv"

    results_df.to_csv(
        output,
        index=False,
    )

    print("\nReport saved:", output)

    print("\n========== VERIFICATION COMPLETE ==========")


if __name__ == "__main__":
    main()
