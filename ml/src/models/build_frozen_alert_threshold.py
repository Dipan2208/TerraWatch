
from pathlib import Path
import math
import warnings

import numpy as np
import pandas as pd

from xgboost import XGBClassifier

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")

# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

INPUT_FILE = (
    ROOT / "ml" / "data" / "processed"
    / "andhra_pradesh_advanced_model_dataset.csv"
)

REPORT_DIR = ROOT / "ml" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_END = "2019-12-31"
DEVELOPMENT_START = "2020-01-01"
DEVELOPMENT_END = "2023-12-31"

THRESHOLD_YEAR = 2021
ALERT_BUDGET = 0.05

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
# 2. LOAD DATA
# ============================================================

print("\n========== TERRAWATCH FROZEN THRESHOLD EXPERIMENT ==========")

df = pd.read_csv(INPUT_FILE)
df["target_date"] = pd.to_datetime(df["target_date"])

required = FEATURES + [
    "location",
    "target_date",
    "target_heavy_rainfall",
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df[required].copy()
df["target_heavy_rainfall"] = (
    df["target_heavy_rainfall"].astype(int)
)

locations = sorted(df["location"].unique())

train_end = pd.Timestamp(TRAIN_END)
development_start = pd.Timestamp(DEVELOPMENT_START)
development_end = pd.Timestamp(DEVELOPMENT_END)

train = df[df["target_date"] <= train_end].copy()

development = df[
    (df["target_date"] >= development_start)
    & (df["target_date"] <= development_end)
].copy()

print("Locations:", len(locations))
print("Training records:", len(train))
print("Training positives:", int(train["target_heavy_rainfall"].sum()))
print("Development records:", len(development))
print(
    "Development dates:",
    development["target_date"].min(),
    "to",
    development["target_date"].max(),
)

if train.empty or development.empty:
    raise ValueError("Training or development data is empty.")

# ============================================================
# 3. MODEL FACTORY
# ============================================================

def make_xgboost_model(positive_weight):

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=400,
            max_depth=3,
            learning_rate=0.03,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5,
            gamma=0.1,
            scale_pos_weight=positive_weight,
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
        )),
    ])

# ============================================================
# 4. LEAVE-ONE-LOCATION-OUT PREDICTIONS
# ============================================================

all_predictions = []

print("\n========== GENERATING OUT-OF-TIME PREDICTIONS ==========")

for index, held_out in enumerate(locations, start=1):

    print(f"\nLocation {index}/{len(locations)}: {held_out}")

    fold_train = train[
        train["location"] != held_out
    ].copy()

    fold_eval = development[
        development["location"] == held_out
    ].copy()

    if fold_train.empty or fold_eval.empty:
        raise ValueError(f"Empty fold for {held_out}")

    X_train = fold_train[FEATURES]
    y_train = fold_train["target_heavy_rainfall"]

    X_eval = fold_eval[FEATURES]

    positive = int(y_train.sum())
    negative = len(y_train) - positive

    if positive == 0:
        raise ValueError(f"No positive training cases for {held_out}")

    positive_weight = negative / positive

    model = make_xgboost_model(positive_weight)

    model.fit(X_train, y_train)

    scores = model.predict_proba(X_eval)[:, 1]

    result = pd.DataFrame({
        "location": held_out,
        "target_date": fold_eval["target_date"].to_numpy(),
        "actual": fold_eval["target_heavy_rainfall"].to_numpy(),
        "xgboost_score": scores,
    })

    all_predictions.append(result)

    print(
        "Training records:", len(fold_train),
        "| Training positives:", positive,
        "| Prediction records:", len(fold_eval),
    )

point = pd.concat(all_predictions, ignore_index=True)

point["target_date"] = pd.to_datetime(point["target_date"])

# ============================================================
# 5. AGGREGATE TO DAILY REGIONAL RANKING SCORES
# ============================================================

daily = (
    point.groupby("target_date")
    .agg(
        actual_daily_event=("actual", "max"),
        xgboost_daily_score=("xgboost_score", "max"),
        evaluated_locations=("location", "nunique"),
    )
    .reset_index()
)

if (daily["evaluated_locations"] != len(locations)).any():
    raise ValueError("Incomplete daily location coverage.")

daily = daily.sort_values("target_date").reset_index(drop=True)

print("\n========== DAILY DATASET ==========")
print("Daily records:", len(daily))
print("Positive event dates:", int(daily["actual_daily_event"].sum()))

# ============================================================
# 6. CHECK PERIOD COVERAGE
# ============================================================

for year in [2020, 2021, 2022, 2023]:

    period = daily[daily["target_date"].dt.year == year]

    if period.empty:
        raise ValueError(f"No predictions for {year}")

    print(
        f"{year}: {len(period)} days | "
        f"Positive event dates: {int(period['actual_daily_event'].sum())}"
    )

# ============================================================
# 7. SELECT THRESHOLD USING 2021 ONLY
# ============================================================

threshold_period = daily[
    daily["target_date"].dt.year == THRESHOLD_YEAR
].copy()

if len(threshold_period) == 0:
    raise ValueError("No 2021 threshold-selection data.")

number_of_alerts = math.ceil(
    ALERT_BUDGET * len(threshold_period)
)

sorted_scores = np.sort(
    threshold_period["xgboost_daily_score"].to_numpy()
)[::-1]

frozen_threshold = float(
    sorted_scores[number_of_alerts - 1]
)

print("\n========== FROZEN ALERT THRESHOLD ==========")
print("Threshold year:", THRESHOLD_YEAR)
print("Threshold selection days:", len(threshold_period))
print("Target alert budget:", f"{ALERT_BUDGET:.0%}")
print("Target alert days:", number_of_alerts)
print("Frozen XGBoost score threshold:", frozen_threshold)

# ============================================================
# 8. APPLY UNCHANGED THRESHOLD TO 2022-2023
# ============================================================

daily["frozen_threshold"] = frozen_threshold

daily["xgboost_alert"] = (
    daily["xgboost_daily_score"] >= frozen_threshold
).astype(int)

daily["period"] = np.select(
    [
        daily["target_date"].dt.year == 2020,
        daily["target_date"].dt.year == 2021,
        daily["target_date"].dt.year.isin([2022, 2023]),
    ],
    [
        "diagnostic_2020",
        "threshold_selection_2021",
        "validation_2022_2023",
    ],
    default="other",
)

# ============================================================
# 9. PERIOD-WISE EVALUATION
# ============================================================

results = []

periods = {
    "2020 diagnostic": [2020],
    "2021 threshold selection": [2021],
    "2022-2023 validation": [2022, 2023],
}

for period_name, years in periods.items():

    subset = daily[
        daily["target_date"].dt.year.isin(years)
    ].copy()

    y_true = subset["actual_daily_event"].to_numpy()
    scores = subset["xgboost_daily_score"].to_numpy()
    alerts = subset["xgboost_alert"].to_numpy()

    tp = int(((y_true == 1) & (alerts == 1)).sum())
    fp = int(((y_true == 0) & (alerts == 1)).sum())
    fn = int(((y_true == 1) & (alerts == 0)).sum())
    tn = int(((y_true == 0) & (alerts == 0)).sum())

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    ap = (
        average_precision_score(y_true, scores)
        if len(np.unique(y_true)) > 1
        else np.nan
    )

    roc = (
        roc_auc_score(y_true, scores)
        if len(np.unique(y_true)) > 1
        else np.nan
    )

    results.append({
        "period": period_name,
        "days": len(subset),
        "positive_event_days": int(y_true.sum()),
        "alert_days": int(alerts.sum()),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": precision,
        "recall": recall,
        "average_precision": ap,
        "roc_auc": roc,
        "frozen_threshold": frozen_threshold,
    })

summary = pd.DataFrame(results)

# ============================================================
# 10. SAVE REPORTS
# ============================================================

point.to_csv(
    REPORT_DIR / "frozen_threshold_point_predictions.csv",
    index=False,
)

daily.to_csv(
    REPORT_DIR / "frozen_threshold_daily_predictions.csv",
    index=False,
)

summary.to_csv(
    REPORT_DIR / "frozen_threshold_development_summary.csv",
    index=False,
)

# ============================================================
# 11. FINAL OUTPUT
# ============================================================

print("\n========== FROZEN THRESHOLD DEVELOPMENT RESULTS ==========")
print(summary.to_string(index=False))

print("\n========== SAVED REPORTS ==========")
print(REPORT_DIR / "frozen_threshold_point_predictions.csv")
print(REPORT_DIR / "frozen_threshold_daily_predictions.csv")
print(REPORT_DIR / "frozen_threshold_development_summary.csv")

print("\nDevelopment experiment completed.")
print("The 2024-2025 test period has NOT been evaluated.")