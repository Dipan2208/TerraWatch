
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


# ==========================================================
# 1. PATHS
# ==========================================================

project_root = Path(__file__).resolve().parents[3]

dataset_path = (
    project_root
    / "ml"
    / "data"
    / "processed"
    / "andhra_pradesh_advanced_model_dataset.csv"
)

daily_predictions_path = (
    project_root
    / "ml"
    / "reports"
    / "daily_event_predictions.csv"
)

report_dir = project_root / "ml" / "reports"
report_dir.mkdir(parents=True, exist_ok=True)

output_path = report_dir / "daily_climatology_benchmark.csv"
predictions_output = report_dir / "daily_climatology_predictions.csv"


# ==========================================================
# 2. LOAD DATA
# ==========================================================

print("\n========== TERRAWATCH CLIMATOLOGY BENCHMARK ==========\n")

df = pd.read_csv(dataset_path)
df["target_date"] = pd.to_datetime(df["target_date"])

required = ["target_date", "target_heavy_rainfall", "location"]

for column in required:
    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")


# ==========================================================
# 3. AGGREGATE LOCATION DATA INTO DAILY EVENTS
# ==========================================================

daily = (
    df.groupby("target_date")
    .agg(
        actual_daily_event=("target_heavy_rainfall", "max"),
        positive_location_days=("target_heavy_rainfall", "sum"),
        monitored_locations=("location", "nunique"),
    )
    .reset_index()
)

daily["month"] = daily["target_date"].dt.month
daily["year"] = daily["target_date"].dt.year

print("Total daily records:", len(daily))
print("Total positive daily events:", int(daily["actual_daily_event"].sum()))


# ==========================================================
# 4. CHRONOLOGICAL SPLIT
# ==========================================================

train = daily[daily["target_date"] <= "2019-12-31"].copy()

validation = daily[
    (daily["target_date"] >= "2022-01-01")
    & (daily["target_date"] <= "2023-12-31")
].copy()

print("\n========== TEMPORAL SPLIT ==========")
print(
    "Training:",
    len(train),
    "dates |",
    int(train["actual_daily_event"].sum()),
    "positive dates",
)

print(
    "Validation:",
    len(validation),
    "dates |",
    int(validation["actual_daily_event"].sum()),
    "positive dates",
)

if train.empty or validation.empty:
    raise ValueError("Training or validation period is empty.")

if train["actual_daily_event"].nunique() != 2:
    raise ValueError("Training period must contain both classes.")

if validation["actual_daily_event"].nunique() != 2:
    raise ValueError("Validation period must contain both classes.")


# ==========================================================
# 5. TRAIN-ONLY CONSTANT PREVALENCE BASELINE
# ==========================================================

training_prevalence = train["actual_daily_event"].mean()

validation["constant_prevalence_score"] = training_prevalence

print("\nTraining daily event prevalence:", round(training_prevalence, 6))


# ==========================================================
# 6. TRAIN-ONLY MONTHLY CLIMATOLOGY
# ==========================================================

monthly_stats = (
    train.groupby("month")["actual_daily_event"]
    .agg(["sum", "count"])
    .reindex(range(1, 13), fill_value=0)
)

# Beta(1,1) smoothing:
# (positive dates + 1) / (total dates + 2)
# This avoids assigning exactly zero probability to a month.

monthly_stats["climatology_probability"] = (
    (monthly_stats["sum"] + 1)
    / (monthly_stats["count"] + 2)
)

monthly_stats = monthly_stats.reset_index()

print("\n========== TRAINING MONTHLY CLIMATOLOGY ==========")

print(
    monthly_stats[
        ["month", "sum", "count", "climatology_probability"]
    ].to_string(index=False)
)

monthly_scores = monthly_stats.set_index("month")[
    "climatology_probability"
]

validation["monthly_climatology_score"] = (
    validation["month"].map(monthly_scores)
)


# ==========================================================
# 7. LOAD EXISTING DAILY MODEL PREDICTIONS
# ==========================================================

model_predictions = pd.read_csv(daily_predictions_path)

model_predictions["target_date"] = pd.to_datetime(
    model_predictions["target_date"]
)

model_columns = [
    "target_date",
    "logistic_max_probability",
    "xgboost_max_probability",
]

for column in model_columns:
    if column not in model_predictions.columns:
        raise ValueError(f"Missing model prediction column: {column}")

validation = validation.merge(
    model_predictions[model_columns],
    on="target_date",
    how="left",
    validate="one_to_one",
)

if validation[
    ["logistic_max_probability", "xgboost_max_probability"]
].isnull().any().any():
    raise ValueError("Some validation dates have no model predictions.")


# ==========================================================
# 8. RANKING COMPARISON
# ==========================================================

print("\n========== DAILY RANKING COMPARISON ==========")

score_columns = {
    "Constant training prevalence": "constant_prevalence_score",
    "Monthly climatology": "monthly_climatology_score",
    "Logistic daily maximum": "logistic_max_probability",
    "XGBoost daily maximum": "xgboost_max_probability",
}

y_true = validation["actual_daily_event"].astype(int)

results = []

for model_name, score_column in score_columns.items():

    scores = validation[score_column]

    ap = average_precision_score(y_true, scores)
    roc = roc_auc_score(y_true, scores)

    result = {
        "model": model_name,
        "average_precision": ap,
        "roc_auc": roc,
    }

    results.append(result)

    print(f"\n{model_name}")
    print(f"Average Precision: {ap:.6f}")
    print(f"ROC-AUC:           {roc:.6f}")


# ==========================================================
# 9. SAVE REPORTS
# ==========================================================

results_df = pd.DataFrame(results)

results_df.to_csv(output_path, index=False)

validation.to_csv(predictions_output, index=False)

print("\n========== BENCHMARK SUMMARY ==========")
print(results_df.to_string(index=False))

print("\nValidation event prevalence:", round(float(y_true.mean()), 6))

print("\nSaved:")
print(output_path)
print(predictions_output)

print("\n========== BENCHMARK COMPLETE ==========")
