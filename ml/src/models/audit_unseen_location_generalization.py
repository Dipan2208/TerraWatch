
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from xgboost import XGBClassifier


warnings.filterwarnings("ignore")


# =========================================================
# 1. PROJECT PATHS
# =========================================================

project_root = Path(__file__).resolve().parents[3]

input_file = (
    project_root
    / "ml"
    / "data"
    / "processed"
    / "andhra_pradesh_advanced_model_dataset.csv"
)

output_dir = project_root / "ml" / "reports"
output_dir.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. CONFIGURATION
# =========================================================

TRAIN_END = "2019-12-31"

VALIDATION_START = "2022-01-01"
VALIDATION_END = "2023-12-31"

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


# =========================================================
# 3. LOAD DATA
# =========================================================

print("\n========== TERRAWATCH UNSEEN LOCATION AUDIT ==========")

df = pd.read_csv(input_file)

df["target_date"] = pd.to_datetime(df["target_date"])

required_columns = (
    FEATURES
    + [
        "location",
        "target_date",
        "target_heavy_rainfall",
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

df = df[required_columns].copy()

df["target_heavy_rainfall"] = (
    df["target_heavy_rainfall"].astype(int)
)

locations = sorted(df["location"].unique())

print("\nTotal locations:", len(locations))
print("Locations:", locations)


# =========================================================
# 4. TEMPORAL SPLIT
# =========================================================

train_end = pd.Timestamp(TRAIN_END)

validation_start = pd.Timestamp(VALIDATION_START)
validation_end = pd.Timestamp(VALIDATION_END)

train_period = df[
    df["target_date"] <= train_end
].copy()

validation_period = df[
    (df["target_date"] >= validation_start)
    & (df["target_date"] <= validation_end)
].copy()

print("\n========== TEMPORAL PERIODS ==========")

print(
    "Training records:",
    len(train_period)
)

print(
    "Training positive cases:",
    train_period["target_heavy_rainfall"].sum()
)

print(
    "Validation records:",
    len(validation_period)
)

print(
    "Validation positive cases:",
    validation_period["target_heavy_rainfall"].sum()
)

if train_period.empty or validation_period.empty:
    raise ValueError("Training or validation dataset is empty.")


# =========================================================
# 5. HELPER FUNCTIONS
# =========================================================

def calculate_metrics(y_true, scores):

    y_true = np.asarray(y_true)
    scores = np.asarray(scores)

    if len(np.unique(y_true)) < 2:
        return {
            "average_precision": np.nan,
            "roc_auc": np.nan,
        }

    return {
        "average_precision": average_precision_score(
            y_true,
            scores
        ),
        "roc_auc": roc_auc_score(
            y_true,
            scores
        ),
    }


def make_logistic_model():

    return Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            ),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=3000,
                    random_state=42
                )
            ),
        ]
    )


def make_xgboost_model(positive_weight):

    return Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "model",
                XGBClassifier(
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
                    n_jobs=-1
                )
            ),
        ]
    )


# =========================================================
# 6. LEAVE-ONE-LOCATION-OUT EXPERIMENT
# =========================================================

all_predictions = []
location_results = []

print("\n========== LEAVE-ONE-LOCATION-OUT ==========")

for index, held_out_location in enumerate(locations, start=1):

    print("\n--------------------------------------------")

    print(
        f"Experiment {index}/{len(locations)}"
    )

    print(
        "Held-out location:",
        held_out_location
    )

    # Train using only the other 14 locations.

    fold_train = train_period[
        train_period["location"] != held_out_location
    ].copy()

    # Evaluate only on the unseen location.

    fold_validation = validation_period[
        validation_period["location"] == held_out_location
    ].copy()

    if fold_train.empty or fold_validation.empty:
        print("Skipping: insufficient records.")
        continue

    X_train = fold_train[FEATURES]
    y_train = fold_train["target_heavy_rainfall"]

    X_validation = fold_validation[FEATURES]
    y_validation = fold_validation["target_heavy_rainfall"]

    positive_count = int(y_train.sum())
    negative_count = len(y_train) - positive_count

    if positive_count == 0:
        print("Skipping: no positive training examples.")
        continue

    positive_weight = negative_count / positive_count

    print("Training records:", len(fold_train))
    print("Training positives:", positive_count)
    print("Validation records:", len(fold_validation))
    print("Validation positives:", int(y_validation.sum()))

    # -----------------------------------------------------
    # LOGISTIC REGRESSION
    # -----------------------------------------------------

    logistic_model = make_logistic_model()

    logistic_model.fit(
        X_train,
        y_train
    )

    logistic_scores = logistic_model.predict_proba(
        X_validation
    )[:, 1]

    # -----------------------------------------------------
    # XGBOOST
    # -----------------------------------------------------

    xgb_model = make_xgboost_model(
        positive_weight
    )

    xgb_model.fit(
        X_train,
        y_train
    )

    xgb_scores = xgb_model.predict_proba(
        X_validation
    )[:, 1]

    # -----------------------------------------------------
    # CONSTANT PREVALENCE BASELINE
    # -----------------------------------------------------

    global_training_prevalence = (
    train_period["target_heavy_rainfall"].mean()
    )

    constant_scores = np.full(
        len(fold_validation),
        global_training_prevalence
    )

    # -----------------------------------------------------
    # MONTH CLIMATOLOGY BASELINE
    # -----------------------------------------------------

    month_statistics = (
        fold_train
        .assign(
            month=fold_train["target_date"].dt.month
        )
        .groupby("month")["target_heavy_rainfall"]
        .agg(["sum", "count"])
    )

    # Beta(1,1) smoothing.

    month_probabilities = (
        (month_statistics["sum"] + 1)
        /
        (month_statistics["count"] + 2)
    )

    validation_months = (
        fold_validation["target_date"].dt.month
    )

    month_scores = (
        validation_months
        .map(month_probabilities)
        .fillna(global_training_prevalence)
        .to_numpy()
    )

    # -----------------------------------------------------
    # SAVE FOLD PREDICTIONS
    # -----------------------------------------------------

    fold_predictions = pd.DataFrame({

        "location": held_out_location,

        "target_date": fold_validation[
            "target_date"
        ].to_numpy(),

        "actual": y_validation.to_numpy(),

        "constant_score": constant_scores,

        "month_climatology_score": month_scores,

        "logistic_score": logistic_scores,

        "xgboost_score": xgb_scores,

    })

    all_predictions.append(fold_predictions)

    # -----------------------------------------------------
    # LOCATION-WISE METRICS
    # -----------------------------------------------------

    for model_name, scores in [
        ("Constant prevalence", constant_scores),
        ("Month climatology", month_scores),
        ("Logistic Regression", logistic_scores),
        ("XGBoost", xgb_scores),
    ]:

        metrics = calculate_metrics(
            y_validation,
            scores
        )

        location_results.append({

            "location": held_out_location,

            "model": model_name,

            "validation_records": len(fold_validation),

            "positive_cases": int(y_validation.sum()),

            "average_precision": metrics[
                "average_precision"
            ],

            "roc_auc": metrics["roc_auc"],

        })

        print(
            f"{model_name}: "
            f"AP={metrics['average_precision']:.6f}, "
            f"ROC-AUC={metrics['roc_auc']:.6f}"
        )


# =========================================================
# 7. COMBINE ALL UNSEEN-LOCATION PREDICTIONS
# =========================================================

if not all_predictions:
    raise ValueError("No valid held-out location predictions.")

predictions = pd.concat(
    all_predictions,
    ignore_index=True
)

location_metrics = pd.DataFrame(
    location_results
)

predictions["target_date"] = pd.to_datetime(
    predictions["target_date"]
)

print("\n========== POOLED UNSEEN-LOCATION RESULTS ==========")

print(
    "Total evaluated records:",
    len(predictions)
)

print(
    "Total positive cases:",
    predictions["actual"].sum()
)


# =========================================================
# 8. POOLED LOCATION-DAY METRICS
# =========================================================

point_results = []

model_columns = {
    "Constant prevalence": "constant_score",
    "Month climatology": "month_climatology_score",
    "Logistic Regression": "logistic_score",
    "XGBoost": "xgboost_score",
}

for model_name, score_column in model_columns.items():

    metrics = calculate_metrics(
        predictions["actual"],
        predictions[score_column]
    )

    point_results.append({

        "model": model_name,

        "average_precision": metrics[
            "average_precision"
        ],

        "roc_auc": metrics["roc_auc"],

    })

point_summary = pd.DataFrame(point_results)

print("\n========== LOCATION-DAY SUMMARY ==========")

print(
    point_summary.to_string(index=False)
)


# =========================================================
# 9. DAILY REGIONAL EVENT AGGREGATION
# =========================================================

daily = (
    predictions
    .groupby("target_date")
    .agg(

        actual=("actual", "max"),

        constant_score=("constant_score", "max"),

        month_climatology_score=(
            "month_climatology_score",
            "max"
        ),

        logistic_score=("logistic_score", "max"),

        xgboost_score=("xgboost_score", "max"),

        evaluated_locations=("location", "nunique"),

    )
    .reset_index()
)

# Every validation date must contain all 15 held-out
# location predictions before regional aggregation.

incomplete_dates = daily[
    daily["evaluated_locations"] != len(locations)
]

if not incomplete_dates.empty:
    print(
        "\nWARNING: Some dates have incomplete location coverage:",
        len(incomplete_dates)
    )

print("\n========== DAILY REGIONAL RESULTS ==========")

daily_results = []

for model_name, score_column in model_columns.items():

    metrics = calculate_metrics(
        daily["actual"],
        daily[score_column]
    )

    daily_results.append({

        "model": model_name,

        "average_precision": metrics[
            "average_precision"
        ],

        "roc_auc": metrics["roc_auc"],

    })

daily_summary = pd.DataFrame(daily_results)

print(
    daily_summary.to_string(index=False)
)


# =========================================================
# 10. SAVE REPORTS
# =========================================================

predictions.to_csv(
    output_dir / "unseen_location_predictions.csv",
    index=False
)

location_metrics.to_csv(
    output_dir / "unseen_location_wise_metrics.csv",
    index=False
)

point_summary.to_csv(
    output_dir / "unseen_location_point_summary.csv",
    index=False
)

daily.to_csv(
    output_dir / "unseen_location_daily_predictions.csv",
    index=False
)

daily_summary.to_csv(
    output_dir / "unseen_location_daily_summary.csv",
    index=False
)


# =========================================================
# 11. FINAL VALIDATION SUMMARY
# =========================================================

print("\n========== FINAL VALIDATION SUMMARY ==========")

print(
    "Evaluated locations:",
    predictions["location"].nunique()
)

print(
    "Evaluated location-days:",
    len(predictions)
)

print(
    "Positive location-days:",
    int(predictions["actual"].sum())
)

print(
    "Evaluated calendar dates:",
    len(daily)
)

print(
    "Positive regional event dates:",
    int(daily["actual"].sum())
)

print("\n========== REPORTS SAVED ==========")

print(
    output_dir / "unseen_location_predictions.csv"
)

print(
    output_dir / "unseen_location_wise_metrics.csv"
)

print(
    output_dir / "unseen_location_point_summary.csv"
)

print(
    output_dir / "unseen_location_daily_predictions.csv"
)

print(
    output_dir / "unseen_location_daily_summary.csv"
)

print("\n========== AUDIT COMPLETE ==========")

