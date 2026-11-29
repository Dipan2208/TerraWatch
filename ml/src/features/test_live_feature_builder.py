
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]

FEATURE_CODE_PATH = PROJECT_ROOT / "ml" / "src" / "features"
sys.path.insert(0, str(FEATURE_CODE_PATH))

from live_feature_builder import build_live_features, MODEL_FEATURES


RAW_DATA_PATH = (
    PROJECT_ROOT
    / "ml"
    / "data"
    / "raw"
    / "andhra_pradesh_weather_15_locations.csv"
)

TRAINING_DATA_PATH = (
    PROJECT_ROOT
    / "ml"
    / "data"
    / "processed"
    / "andhra_pradesh_advanced_model_dataset.csv"
)


def main():
    print("\n========== TERRAWATCH LIVE FEATURE TEST ==========\n")

    print("Loading historical weather data...")
    raw = pd.read_csv(RAW_DATA_PATH)

    print("Loading advanced training dataset...")
    training = pd.read_csv(TRAINING_DATA_PATH)

    # Select a location and a valid training row.
    location = "Amaravati"

    training["time"] = pd.to_datetime(training["time"])
    raw["time"] = pd.to_datetime(raw["time"])

    location_training = (
        training[training["location"] == location]
        .sort_values("time")
        .reset_index(drop=True)
    )

    if location_training.empty:
        raise ValueError(
            f"No training records found for {location}."
        )

    # Use a row with sufficient historical data.
    expected_row = location_training.iloc[0]
    issue_date = expected_row["time"]

    print(f"Location: {location}")
    print(f"Issue date: {issue_date.date()}")

    # Supply only weather records strictly before issue_date.
    historical_weather = raw[
        (raw["location"] == location)
        & (raw["time"] < issue_date)
    ].copy()

    generated_features = build_live_features(
        weather_records=historical_weather,
        issue_date=str(issue_date.date()),
    )

    print("\nComparing generated features with training features...\n")

    mismatches = []

    for feature in MODEL_FEATURES:
        expected = float(expected_row[feature])
        actual = float(generated_features[feature])

        passed = np.isclose(
            expected,
            actual,
            rtol=1e-9,
            atol=1e-9,
        )

        print(
            f"{feature}: "
            f"{'PASS' if passed else 'FAIL'} "
            f"| Training={expected:.10f} "
            f"| Live={actual:.10f}"
        )

        if not passed:
            mismatches.append(feature)

    print("\n========== TEST SUMMARY ==========")

    if mismatches:
        print("Feature consistency test FAILED.")
        print("Mismatched features:", mismatches)
        raise AssertionError(
            "Live features do not match training features."
        )

    print("All 17 features match the training dataset.")
    print("Live feature builder validation successful.")


if __name__ == "__main__":
    main()
