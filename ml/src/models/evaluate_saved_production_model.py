
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = PROJECT_ROOT / "ml/models/terrawatch_rainfall_risk.joblib"
METADATA_PATH = PROJECT_ROOT / "ml/models/terrawatch_model_metadata.json"
DATA_PATH = (
    PROJECT_ROOT
    / "ml/data/processed/andhra_pradesh_advanced_model_dataset.csv"
)

EVALUATION_START = "2024-01-01"
EVALUATION_END = "2025-12-31"


def calculate_metrics(y_true, y_score):
    y_true = pd.Series(y_true).reset_index(drop=True)
    y_score = pd.Series(y_score).reset_index(drop=True)

    return {
        "records": len(y_true),
        "positive_events": int(y_true.sum()),
        "prevalence": float(y_true.mean()),
        "average_precision": float(
            average_precision_score(y_true, y_score)
        ),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "brier_score": float(brier_score_loss(y_true, y_score)),
        "mean_predicted_probability": float(y_score.mean()),
    }


def print_metrics(title, metrics):
    print(f"\n========== {title} ==========")

    for key, value in metrics.items():
        print(f"{key}: {value}")


def validate_evaluation_dataset(test, features, metadata):
    expected_locations = metadata.get("location_count", 15)

    expected_dates = pd.date_range(
        EVALUATION_START,
        EVALUATION_END,
        freq="D",
    )

    if test.empty:
        raise ValueError("Evaluation dataset is empty.")

    if test["target_date"].nunique() != len(expected_dates):
        raise ValueError("Unexpected number of evaluation dates.")

    if set(test["target_date"].unique()) != set(expected_dates):
        raise ValueError("Evaluation dates are incomplete.")

    if test["location"].nunique() != expected_locations:
        raise ValueError("Unexpected number of evaluation locations.")

    if test.duplicated(["target_date", "location"]).any():
        raise ValueError("Duplicate date-location records found.")

    records_per_date = test.groupby("target_date").size()

    if not (records_per_date == expected_locations).all():
        raise ValueError("Incomplete location coverage on one or more dates.")

    if len(test) != len(expected_dates) * expected_locations:
        raise ValueError("Unexpected evaluation record count.")

    if not test["target_heavy_rainfall"].isin([0, 1]).all():
        raise ValueError("Target contains values other than 0 and 1.")

    if test[features].isna().any().any():
        raise ValueError("Missing values found in model features.")

    feature_values = test[features].to_numpy(dtype=float)

    if not np.isfinite(feature_values).all():
        raise ValueError("Non-finite values found in model features.")

    print("\nDATASET INTEGRITY VALIDATION")
    print("Evaluation records:", len(test))
    print("Unique dates:", test["target_date"].nunique())
    print("Unique locations:", test["location"].nunique())
    print("Records per date:", expected_locations)
    print("Duplicate date-location pairs:", 0)
    print("Target validation: PASSED")
    print("Feature validation: PASSED")


def main():
    print("Loading saved production model...")

    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    features = metadata["features"]

    print("Model:", metadata["model_name"])
    print("Feature count:", len(features))

    print("\nLoading evaluation dataset...")

    data = pd.read_csv(DATA_PATH)
    data["target_date"] = pd.to_datetime(data["target_date"])

    test = data[
        (data["target_date"] >= EVALUATION_START)
        & (data["target_date"] <= EVALUATION_END)
    ].copy()

    missing_features = [
        feature for feature in features
        if feature not in test.columns
    ]

    if missing_features:
        raise ValueError(f"Missing features: {missing_features}")

    validate_evaluation_dataset(test, features, metadata)

    model_features = getattr(model, "feature_names_in_", None)

    if model_features is not None:
        if list(model_features) != features:
            raise ValueError(
                "Metadata feature order differs from model feature order."
            )

        print("Model feature order: VERIFIED")
    else:
        print("Model feature order: feature_names_in_ unavailable")

    print("\nGenerating predictions using the saved artifact...")

    probabilities = model.predict_proba(test[features])[:, 1]

    if len(probabilities) != len(test):
        raise ValueError("Prediction count does not match test records.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probability output.")

    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Probability values outside [0, 1].")

    test["predicted_risk"] = probabilities

    # Point-level evaluation
    point_metrics = calculate_metrics(
        test["target_heavy_rainfall"],
        test["predicted_risk"],
    )

    print_metrics("POINT-LEVEL PRODUCTION MODEL", point_metrics)

    # Daily evaluation: maximum risk across all locations per date.
    daily = (
        test.groupby("target_date")
        .agg(
            actual_event=("target_heavy_rainfall", "max"),
            predicted_risk=("predicted_risk", "max"),
        )
        .reset_index()
    )

    if len(daily) != 731:
        raise ValueError("Unexpected daily aggregation record count.")

    daily_metrics = calculate_metrics(
        daily["actual_event"],
        daily["predicted_risk"],
    )

    print_metrics("DAILY PRODUCTION MODEL", daily_metrics)

    # Retrospective constant-prevalence reference baselines.
    point_prevalence = test["target_heavy_rainfall"].mean()
    daily_prevalence = daily["actual_event"].mean()

    point_baseline = [point_prevalence] * len(test)
    daily_baseline = [daily_prevalence] * len(daily)

    print_metrics(
        "POINT-LEVEL PREVALENCE BASELINE",
        calculate_metrics(test["target_heavy_rainfall"], point_baseline),
    )

    print_metrics(
        "DAILY PREVALENCE BASELINE",
        calculate_metrics(daily["actual_event"], daily_baseline),
    )

    # Save reproducible evaluation outputs.
    reports_dir = PROJECT_ROOT / "ml" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    test.to_csv(
        reports_dir / "saved_production_point_predictions.csv",
        index=False,
    )

    daily.to_csv(
        reports_dir / "saved_production_daily_predictions.csv",
        index=False,
    )

    print("\nEvaluation files saved:")
    print(
        "Point predictions:",
        reports_dir / "saved_production_point_predictions.csv",
    )
    print(
        "Daily predictions:",
        reports_dir / "saved_production_daily_predictions.csv",
    )

    print("\nEvaluation completed.")
    print("No model retraining or model-file modification performed.")


if __name__ == "__main__":
    main()
