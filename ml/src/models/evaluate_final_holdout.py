from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = (
    PROJECT_ROOT
    / "ml"
    / "data"
    / "processed"
    / "andhra_pradesh_advanced_model_dataset.csv"
)

REPORT_DIR = PROJECT_ROOT / "ml" / "reports"

TRAIN_END = "2019-12-31"

CALIBRATION_START = "2020-01-01"
CALIBRATION_END = "2021-12-31"

TEST_START = "2024-01-01"
TEST_END = "2025-12-31"

TARGET_COLUMN = "target_heavy_rainfall"

FEATURES = [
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


# ============================================================
# MODEL
# ============================================================

def create_model():

    return Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=3000,
                    random_state=42,
                ),
            ),
        ]
    )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, scores, level):

    y_true = np.asarray(y_true)
    scores = np.asarray(scores)

    return {
        "evaluation_level": level,
        "records": len(y_true),
        "positive_events": int(y_true.sum()),
        "event_prevalence": float(y_true.mean()),
        "average_precision": float(
            average_precision_score(y_true, scores)
        ),
        "roc_auc": float(
            roc_auc_score(y_true, scores)
        ),
        "brier_score": float(
            brier_score_loss(y_true, scores)
        ),
        "mean_predicted_score": float(scores.mean()),
    }


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    print("\n========== TERRAWATCH FINAL HOLDOUT EVALUATION ==========")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = (
        FEATURES
        + [
            "location",
            "target_date",
            TARGET_COLUMN,
        ]
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df["target_date"] = pd.to_datetime(
        df["target_date"]
    )

    df = df.sort_values(
        ["location", "target_date"]
    ).reset_index(drop=True)

    locations = sorted(
        df["location"].dropna().unique()
    )

    print(f"Locations: {len(locations)}")
    print(f"Total dataset records: {len(df)}")

    point_predictions = []

    # --------------------------------------------------------
    # LEAVE-ONE-LOCATION-OUT EVALUATION
    # --------------------------------------------------------

    for fold_number, held_out_location in enumerate(
        locations,
        start=1,
    ):

        print(
            f"\nLocation {fold_number}/{len(locations)}: "
            f"{held_out_location}"
        )

        # Train on 14 locations, through 2019.
        train = df[
            (df["location"] != held_out_location)
            & (
                df["target_date"]
                <= pd.Timestamp(TRAIN_END)
            )
        ].copy()

        # Calibrate on 14 locations, during 2020-2021.
        calibration = df[
            (df["location"] != held_out_location)
            & (
                df["target_date"]
                >= pd.Timestamp(CALIBRATION_START)
            )
            & (
                df["target_date"]
                <= pd.Timestamp(CALIBRATION_END)
            )
        ].copy()

        # Test only on the held-out location, during 2024-2025.
        test = df[
            (df["location"] == held_out_location)
            & (
                df["target_date"]
                >= pd.Timestamp(TEST_START)
            )
            & (
                df["target_date"]
                <= pd.Timestamp(TEST_END)
            )
        ].copy()

        if train.empty or calibration.empty or test.empty:
            print("Skipping fold: insufficient records.")
            continue

        X_train = train[FEATURES]
        y_train = train[TARGET_COLUMN].astype(int)

        X_cal = calibration[FEATURES]
        y_cal = calibration[TARGET_COLUMN].astype(int)

        X_test = test[FEATURES]
        y_test = test[TARGET_COLUMN].astype(int)

        if y_train.nunique() < 2:
            print("Skipping fold: training has one class.")
            continue

        if y_cal.nunique() < 2:
            print("Skipping fold: calibration has one class.")
            continue

        # Fit base model only on the training period.
        base_model = create_model()

        base_model.fit(
            X_train,
            y_train,
        )

        # Freeze the fitted model and calibrate using
        # the separate 2020-2021 calibration period.
        calibrated_model = CalibratedClassifierCV(
            estimator=FrozenEstimator(base_model),
            method="sigmoid",
        )

        calibrated_model.fit(
            X_cal,
            y_cal,
        )

        # Generate probabilities for the unseen location.
        probabilities = calibrated_model.predict_proba(
            X_test
        )[:, 1]

        fold_results = test[
            [
                "location",
                "target_date",
                TARGET_COLUMN,
            ]
        ].copy()

        fold_results["predicted_risk"] = probabilities

        fold_results["fold_location"] = held_out_location

        point_predictions.append(fold_results)

        print(f"Training records: {len(train)}")
        print(f"Calibration records: {len(calibration)}")
        print(f"Test records: {len(test)}")
        print(f"Test positives: {int(y_test.sum())}")

    # --------------------------------------------------------
    # COMBINE ALL HELD-OUT LOCATIONS
    # --------------------------------------------------------

    if not point_predictions:
        raise RuntimeError(
            "No successful LOLO evaluation folds."
        )

    point_df = pd.concat(
        point_predictions,
        ignore_index=True,
    )

    point_df = point_df.sort_values(
        ["target_date", "location"]
    ).reset_index(drop=True)

    point_path = (
        REPORT_DIR
        / "final_holdout_point_predictions.csv"
    )

    point_df.to_csv(
        point_path,
        index=False,
    )

    # --------------------------------------------------------
    # POINT-LEVEL METRICS
    # --------------------------------------------------------

    point_metrics = calculate_metrics(
        point_df[TARGET_COLUMN],
        point_df["predicted_risk"],
        "point",
    )

    # --------------------------------------------------------
    # DAILY EVENT AGGREGATION
    # --------------------------------------------------------

    daily_df = (
        point_df.groupby("target_date")
        .agg(
            actual_daily_event=(
                TARGET_COLUMN,
                "max",
            ),
            daily_risk_score=(
                "predicted_risk",
                "max",
            ),
            evaluated_locations=(
                "location",
                "nunique",
            ),
        )
        .reset_index()
    )

    daily_path = (
        REPORT_DIR
        / "final_holdout_daily_predictions.csv"
    )

    daily_df.to_csv(
        daily_path,
        index=False,
    )

    daily_metrics = calculate_metrics(
        daily_df["actual_daily_event"],
        daily_df["daily_risk_score"],
        "daily",
    )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    summary = pd.DataFrame(
        [
            point_metrics,
            daily_metrics,
        ]
    )

    summary["test_start"] = TEST_START
    summary["test_end"] = TEST_END
    summary["training_end"] = TRAIN_END
    summary["calibration_start"] = CALIBRATION_START
    summary["calibration_end"] = CALIBRATION_END
    summary["model"] = "Balanced Logistic Regression + Sigmoid"
    summary["evaluation"] = "Leave-One-Location-Out"

    summary_path = (
        REPORT_DIR
        / "final_holdout_metrics.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    print("\n========== FINAL TEST RESULTS ==========")

    print(
        f"Point-level records: {len(point_df)}"
    )

    print(
        f"Point-level positive events: "
        f"{int(point_df[TARGET_COLUMN].sum())}"
    )

    print(
        f"Daily records: {len(daily_df)}"
    )

    print(
        f"Positive daily events: "
        f"{int(daily_df['actual_daily_event'].sum())}"
    )

    print("\nPOINT-LEVEL METRICS")

    for key, value in point_metrics.items():
        print(f"{key}: {value}")

    print("\nDAILY-LEVEL METRICS")

    for key, value in daily_metrics.items():
        print(f"{key}: {value}")

    print("\n========== FILES GENERATED ==========")

    print(point_path)
    print(daily_path)
    print(summary_path)

    print("\nFinal holdout evaluation completed.")


if __name__ == "__main__":
    main()