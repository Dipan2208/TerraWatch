
from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
)

# ==========================================================
# 1. PATHS
# ==========================================================

project_root = Path(__file__).resolve().parents[3]

input_path = (
    project_root
    / "ml"
    / "reports"
    / "xgboost_comparison_predictions.csv"
)

report_dir = project_root / "ml" / "reports"
report_dir.mkdir(parents=True, exist_ok=True)

daily_output = report_dir / "daily_event_predictions.csv"
metrics_output = report_dir / "daily_event_metrics.csv"

thresholds = [0.005, 0.01, 0.02]

# ==========================================================
# 2. LOAD DATA
# ==========================================================

print("\n========== TERRAWATCH DAILY EVENT AUDIT ==========\n")

df = pd.read_csv(input_path)
df["target_date"] = pd.to_datetime(df["target_date"])

# ==========================================================
# 3. AGGREGATE 15 LOCATIONS INTO DAILY RECORDS
# ==========================================================

daily = (
    df.groupby("target_date")
    .agg(
        actual_daily_event=("actual_heavy_rainfall", "max"),

        positive_location_days=("actual_heavy_rainfall", "sum"),

        logistic_max_probability=(
            "logistic_calibrated_probability", "max"
        ),

        xgboost_max_probability=(
            "xgboost_calibrated_probability", "max"
        ),

        logistic_point_alerts=(
            "logistic_calibrated_probability",
            lambda x: int((x >= 0.005).sum()),
        ),

        xgboost_point_alerts=(
            "xgboost_calibrated_probability",
            lambda x: int((x >= 0.005).sum()),
        ),

        actual_positive_locations=(
            "location",
            lambda x: ", ".join(
                sorted(
                    df.loc[
                        x.index,
                        "location"
                    ][
                        df.loc[
                            x.index,
                            "actual_heavy_rainfall"
                        ] == 1
                    ].unique()
                )
            ),
        ),
    )
    .reset_index()
)

daily["year"] = daily["target_date"].dt.year
daily["month"] = daily["target_date"].dt.month

daily.to_csv(daily_output, index=False)

y_true = daily["actual_daily_event"].astype(int)

print("Total calendar dates:", len(daily))
print("Dates with at least one positive location:", int(y_true.sum()))
print("Dates without positive locations:", int((y_true == 0).sum()))
print(
    "Dates with multiple positive locations:",
    int((daily["positive_location_days"] > 1).sum()),
)

# ==========================================================
# 4. DAILY RANKING PERFORMANCE
# ==========================================================

print("\n========== DAILY RANKING PERFORMANCE ==========")

model_probabilities = {
    "Logistic": daily["logistic_max_probability"],
    "XGBoost": daily["xgboost_max_probability"],
}

ranking_rows = []

for model_name, probabilities in model_probabilities.items():

    ap = average_precision_score(y_true, probabilities)
    roc = roc_auc_score(y_true, probabilities)

    result = {
        "model": model_name,
        "positive_dates": int(y_true.sum()),
        "total_dates": len(daily),
        "average_precision": ap,
        "roc_auc": roc,
    }

    ranking_rows.append(result)

    print(f"\n{model_name}")
    print(f"Daily Average Precision: {ap:.6f}")
    print(f"Daily ROC-AUC:           {roc:.6f}")

# ==========================================================
# 5. DAILY EVENT DETECTION AT DIFFERENT THRESHOLDS
# ==========================================================

print("\n========== DAILY EVENT THRESHOLD ANALYSIS ==========")

threshold_rows = []

for model_name, probabilities in model_probabilities.items():

    for threshold in thresholds:

        predicted = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            predicted,
            labels=[0, 1],
        ).ravel()

        precision = tp / (tp + fp) if (tp + fp) else 0
        recall = tp / (tp + fn) if (tp + fn) else 0

        result = {
            "model": model_name,
            "threshold": threshold,
            "daily_alerts": int(predicted.sum()),
            "TP_dates": tp,
            "FP_dates": fp,
            "FN_dates": fn,
            "TN_dates": tn,
            "daily_precision": precision,
            "daily_recall": recall,
        }

        threshold_rows.append(result)

        print(
            f"\n{model_name} | Threshold {threshold:.3f}"
            f"\n  Alert dates: {int(predicted.sum())}"
            f"\n  TP dates:    {tp}"
            f"\n  FP dates:    {fp}"
            f"\n  FN dates:    {fn}"
            f"\n  TN dates:    {tn}"
            f"\n  Precision:   {precision:.6f}"
            f"\n  Recall:      {recall:.6f}"
        )

# ==========================================================
# 6. LOCATION-LEVEL CAPTURE ON POSITIVE DATES
# ==========================================================

print("\n========== POSITIVE LOCATION-DAY CAPTURE ==========")

positive_rows = df[df["actual_heavy_rainfall"] == 1].copy()

for model_name, probability_column in [
    ("Logistic", "logistic_calibrated_probability"),
    ("XGBoost", "xgboost_calibrated_probability"),
]:

    print(f"\n{model_name}")

    for threshold in thresholds:

        captured = (
            positive_rows[probability_column] >= threshold
        ).sum()

        total = len(positive_rows)

        print(
            f"Threshold {threshold:.3f}: "
            f"{captured}/{total} positive location-days captured"
        )

# ==========================================================
# 7. INSPECT EACH POSITIVE DATE
# ==========================================================

positive_daily = daily[daily["actual_daily_event"] == 1].copy()

print("\n========== POSITIVE DATE DETAILS ==========")

print(
    positive_daily[
        [
            "target_date",
            "positive_location_days",
            "actual_positive_locations",
            "logistic_max_probability",
            "xgboost_max_probability",
            "logistic_point_alerts",
            "xgboost_point_alerts",
        ]
    ].to_string(index=False)
)

# ==========================================================
# 8. SAVE METRICS
# ==========================================================

ranking_df = pd.DataFrame(ranking_rows)
threshold_df = pd.DataFrame(threshold_rows)

ranking_df.to_csv(
    report_dir / "daily_event_ranking_metrics.csv",
    index=False,
)

threshold_df.to_csv(metrics_output, index=False)

print("\n========== REPORTS SAVED ==========")
print(daily_output)
print(report_dir / "daily_event_ranking_metrics.csv")
print(metrics_output)

print("\n========== DAILY EVENT AUDIT COMPLETE ==========")
