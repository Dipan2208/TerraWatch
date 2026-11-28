
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = (
    PROJECT_ROOT
    / "ml"
    / "data"
    / "processed"
    / "andhra_pradesh_advanced_model_dataset.csv"
)

PREDICTIONS_PATH = (
    PROJECT_ROOT
    / "ml"
    / "reports"
    / "final_holdout_daily_predictions.csv"
)

REPORT_PATH = (
    PROJECT_ROOT
    / "ml"
    / "reports"
    / "final_holdout_daily_benchmark.csv"
)

TRAIN_END = "2019-12-31"


def calculate_metrics(y_true, scores, model_name):

    return {
        "model": model_name,
        "records": len(y_true),
        "positive_days": int(y_true.sum()),
        "average_precision": average_precision_score(
            y_true, scores
        ),
        "roc_auc": roc_auc_score(
            y_true, scores
        ),
        "brier_score": brier_score_loss(
            y_true, scores
        ),
        "mean_score": scores.mean(),
    }


def main():

    print("\n========== FINAL HOLDOUT DAILY BENCHMARK ==========")

    source = pd.read_csv(DATA_PATH)
    predictions = pd.read_csv(PREDICTIONS_PATH)

    source["target_date"] = pd.to_datetime(
        source["target_date"]
    )

    predictions["target_date"] = pd.to_datetime(
        predictions["target_date"]
    )

    # Aggregate historical location-level labels into
    # regional daily event labels.
    historical_daily = (
        source.groupby("target_date")
        .agg(
            actual_daily_event=(
                "target_heavy_rainfall",
                "max",
            )
        )
        .reset_index()
    )

    # Use only data available through 2019.
    training_daily = historical_daily[
        historical_daily["target_date"]
        <= pd.Timestamp(TRAIN_END)
    ].copy()

    training_prevalence = (
        training_daily["actual_daily_event"].mean()
    )

    training_daily["month"] = (
        training_daily["target_date"].dt.month
    )

    # Beta(1,1) smoothed monthly event frequencies.
    monthly_stats = (
        training_daily.groupby("month")[
            "actual_daily_event"
        ]
        .agg(["sum", "count"])
    )

    monthly_scores = (
        (monthly_stats["sum"] + 1)
        / (monthly_stats["count"] + 2)
    )

    predictions["month"] = (
        predictions["target_date"].dt.month
    )

    predictions["constant_score"] = training_prevalence

    predictions["monthly_climatology_score"] = (
        predictions["month"].map(monthly_scores)
    )

    if predictions["monthly_climatology_score"].isna().any():
        raise ValueError(
            "Missing monthly climatology scores."
        )

    y_true = predictions["actual_daily_event"].astype(int)

    results = []

    results.append(
        calculate_metrics(
            y_true,
            predictions["constant_score"],
            "Constant historical prevalence",
        )
    )

    results.append(
        calculate_metrics(
            y_true,
            predictions["monthly_climatology_score"],
            "Monthly climatology",
        )
    )

    results.append(
        calculate_metrics(
            y_true,
            predictions["daily_risk_score"],
            "TerraWatch Logistic Regression",
        )
    )

    results_df = pd.DataFrame(results)

    results_df["test_start"] = (
        predictions["target_date"].min().date()
    )

    results_df["test_end"] = (
        predictions["target_date"].max().date()
    )

    results_df["training_end"] = TRAIN_END

    results_df.to_csv(
        REPORT_PATH,
        index=False,
    )

    print("\nTraining daily records:", len(training_daily))
    print(
        "Training positive event days:",
        int(training_daily["actual_daily_event"].sum()),
    )

    print("\nFINAL HOLDOUT BENCHMARK")

    print(
        results_df[
            [
                "model",
                "records",
                "positive_days",
                "average_precision",
                "roc_auc",
                "brier_score",
            ]
        ].to_string(index=False)
    )

    print("\nSaved:", REPORT_PATH)


if __name__ == "__main__":
    main()
