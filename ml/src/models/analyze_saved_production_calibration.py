
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
REPORTS_DIR = PROJECT_ROOT / "ml" / "reports"


def analyze_calibration(file_name, target_column, probability_column):
    path = REPORTS_DIR / file_name

    if not path.exists():
        raise FileNotFoundError(f"Prediction file not found: {path}")

    data = pd.read_csv(path)

    required_columns = [target_column, probability_column]

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    data = data[required_columns].copy()

    if data.isna().any().any():
        raise ValueError("Missing values found in calibration data.")

    if not data[target_column].isin([0, 1]).all():
        raise ValueError("Target contains values other than 0 and 1.")

    probabilities = data[probability_column].to_numpy(dtype=float)

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities found.")

    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Probabilities outside [0, 1].")

    if data[target_column].sum() == 0:
        raise ValueError("Calibration data contains no positive events.")

    data["risk_group"] = pd.qcut(
        data[probability_column],
        q=5,
        labels=False,
        duplicates="drop",
    )

    if data["risk_group"].isna().any():
        raise ValueError("Unable to assign every record to a risk group.")

    summary = (
        data.groupby("risk_group", observed=True)
        .agg(
            records=(target_column, "size"),
            actual_events=(target_column, "sum"),
            mean_predicted_probability=(probability_column, "mean"),
            observed_event_rate=(target_column, "mean"),
            minimum_probability=(probability_column, "min"),
            maximum_probability=(probability_column, "max"),
        )
        .reset_index()
    )

    weights = summary["records"] / summary["records"].sum()

    ece = (
        weights
        * (
            summary["mean_predicted_probability"]
            - summary["observed_event_rate"]
        ).abs()
    ).sum()

    print(f"\n========== {file_name} ==========")
    print(summary.to_string(index=False))
    print(f"\nExpected Calibration Error: {ece:.8f}")
    print("Total records:", len(data))
    print("Total positive events:", int(data[target_column].sum()))


def main():
    analyze_calibration(
        "saved_production_point_predictions.csv",
        "target_heavy_rainfall",
        "predicted_risk",
    )

    analyze_calibration(
        "saved_production_daily_predictions.csv",
        "actual_event",
        "predicted_risk",
    )


if __name__ == "__main__":
    main()
