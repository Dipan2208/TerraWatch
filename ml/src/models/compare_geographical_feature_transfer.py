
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

advanced_file = (
    project_root
    / "ml"
    / "data"
    / "processed"
    / "andhra_pradesh_advanced_model_dataset.csv"
)

raw_file = (
    project_root
    / "ml"
    / "data"
    / "raw"
    / "andhra_pradesh_weather_15_locations.csv"
)

output_dir = project_root / "ml" / "reports"
output_dir.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. CONFIGURATION
# =========================================================

TRAIN_END = "2019-12-31"

VALIDATION_START = "2022-01-01"
VALIDATION_END = "2023-12-31"

WEATHER_FEATURES = [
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
# 3. HELPER FUNCTIONS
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
# 4. LOAD DATA
# =========================================================

print("\n========== TERRAWATCH GEOGRAPHICAL TRANSFER ==========")

df = pd.read_csv(advanced_file)
raw = pd.read_csv(raw_file)

df["target_date"] = pd.to_datetime(
    df["target_date"]
)

required_columns = (
    WEATHER_FEATURES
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
        f"Missing advanced dataset columns: {missing_columns}"
    )


# =========================================================
# 5. IDENTIFY COORDINATE COLUMNS
# =========================================================

# Prefer the originally requested city-area coordinates.
# Fall back to returned coordinates if necessary.

coordinate_pairs = [
    ("requested_latitude", "requested_longitude"),
    ("latitude", "longitude"),
]

coordinate_columns = None

for lat_candidate, lon_candidate in coordinate_pairs:

    if (
        lat_candidate in raw.columns
        and lon_candidate in raw.columns
    ):
        coordinate_columns = (
            lat_candidate,
            lon_candidate
        )
        break

if coordinate_columns is None:

    raise ValueError(
        "Could not identify latitude/longitude columns "
        "in the raw CSV. Available columns:\n"
        + str(raw.columns.tolist())
    )

lat_column, lon_column = coordinate_columns

print("\nCoordinate columns selected:")
print("Latitude:", lat_column)
print("Longitude:", lon_column)


# =========================================================
# 6. VALIDATE LOCATION COORDINATES
# =========================================================

raw[lat_column] = pd.to_numeric(
    raw[lat_column],
    errors="coerce"
)

raw[lon_column] = pd.to_numeric(
    raw[lon_column],
    errors="coerce"
)

coordinate_check = (
    raw.groupby("location")[
        [lat_column, lon_column]
    ]
    .nunique(dropna=True)
)

invalid_locations = coordinate_check[
    (coordinate_check[lat_column] != 1)
    | (coordinate_check[lon_column] != 1)
]

if not invalid_locations.empty:

    raise ValueError(
        "Some locations do not have exactly one "
        "consistent coordinate pair:\n"
        + str(invalid_locations)
    )

coordinates = (
    raw[
        ["location", lat_column, lon_column]
    ]
    .drop_duplicates()
    .rename(
        columns={
            lat_column: "latitude",
            lon_column: "longitude",
        }
    )
)

if coordinates[
    ["latitude", "longitude"]
].isna().any().any():

    raise ValueError("Missing location coordinates detected.")

if coordinates["location"].duplicated().any():

    raise ValueError("Duplicate location coordinate mappings detected.")

df = df.merge(
    coordinates,
    on="location",
    how="left",
    validate="many_to_one"
)

if df[
    ["latitude", "longitude"]
].isna().any().any():

    raise ValueError(
        "Some advanced dataset locations have no coordinate mapping."
    )

print("\n========== COORDINATE VALIDATION ==========")

print("Mapped locations:", len(coordinates))

print(
    coordinates.sort_values("location").to_string(
        index=False
    )
)


# =========================================================
# 7. CREATE GEOGRAPHICAL FEATURES
# =========================================================

df["latitude_squared"] = df["latitude"] ** 2

df["longitude_squared"] = df["longitude"] ** 2

df["latitude_longitude_interaction"] = (
    df["latitude"] * df["longitude"]
)


# =========================================================
# 8. DEFINE THREE FEATURE CONFIGURATIONS
# =========================================================

feature_configurations = {

    "Weather only": WEATHER_FEATURES,

    "Weather + geography": (
        WEATHER_FEATURES
        + [
            "latitude",
            "longitude",
        ]
    ),

    "Weather + geography interactions": (
        WEATHER_FEATURES
        + [
            "latitude",
            "longitude",
            "latitude_squared",
            "longitude_squared",
            "latitude_longitude_interaction",
        ]
    ),

}

print("\n========== FEATURE CONFIGURATIONS ==========")

for name, features in feature_configurations.items():

    print(
        f"{name}: {len(features)} features"
    )


# =========================================================
# 9. TEMPORAL SPLIT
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

locations = sorted(df["location"].unique())

global_training_prevalence = (
    train_period["target_heavy_rainfall"].mean()
)

print("\n========== TEMPORAL DATA ==========")

print("Locations:", len(locations))

print("Training records:", len(train_period))

print(
    "Training positives:",
    int(train_period["target_heavy_rainfall"].sum())
)

print("Validation records:", len(validation_period))

print(
    "Validation positives:",
    int(validation_period["target_heavy_rainfall"].sum())
)

print(
    "Global training prevalence:",
    round(global_training_prevalence, 6)
)


# =========================================================
# 10. LEAVE-ONE-LOCATION-OUT EXPERIMENT
# =========================================================

all_predictions = []

location_results = []

print("\n========== GEOGRAPHICAL FEATURE EXPERIMENT ==========")

total_folds = len(locations)

for fold_number, held_out_location in enumerate(
    locations,
    start=1
):

    print("\n--------------------------------------------")

    print(
        f"LOCATION FOLD {fold_number}/{total_folds}: "
        f"{held_out_location}"
    )

    fold_train = train_period[
        train_period["location"] != held_out_location
    ].copy()

    fold_validation = validation_period[
        validation_period["location"] == held_out_location
    ].copy()

    if fold_train.empty or fold_validation.empty:

        print("Skipping: insufficient data.")

        continue

    y_train = fold_train[
        "target_heavy_rainfall"
    ]

    y_validation = fold_validation[
        "target_heavy_rainfall"
    ]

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
    # TEST EACH FEATURE CONFIGURATION
    # -----------------------------------------------------

    for configuration_name, features in (
        feature_configurations.items()
    ):

        print("\nFeature configuration:", configuration_name)

        X_train = fold_train[features]

        X_validation = fold_validation[features]

        # ---------------- LOGISTIC REGRESSION -------------

        logistic_model = make_logistic_model()

        logistic_model.fit(
            X_train,
            y_train
        )

        logistic_scores = logistic_model.predict_proba(
            X_validation
        )[:, 1]

        # ---------------- XGBOOST -------------------------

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

        # ---------------- SAVE PREDICTIONS ----------------

        fold_predictions = pd.DataFrame({

            "location": held_out_location,

            "target_date": fold_validation[
                "target_date"
            ].to_numpy(),

            "actual": y_validation.to_numpy(),

            "feature_configuration": configuration_name,

            "constant_score": global_training_prevalence,

            "month_climatology_score": month_scores,

            "logistic_score": logistic_scores,

            "xgboost_score": xgb_scores,

        })

        all_predictions.append(fold_predictions)

        # ---------------- FOLD METRICS --------------------

        for model_name, scores in [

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

                "feature_configuration": configuration_name,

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
# 11. COMBINE PREDICTIONS
# =========================================================

if not all_predictions:

    raise ValueError("No valid predictions were generated.")

predictions = pd.concat(
    all_predictions,
    ignore_index=True
)

predictions["target_date"] = pd.to_datetime(
    predictions["target_date"]
)

location_metrics = pd.DataFrame(
    location_results
)


# =========================================================
# 12. POOLED LOCATION-DAY COMPARISON
# =========================================================

print("\n========== POOLED LOCATION-DAY COMPARISON ==========")

point_results = []

for configuration_name in feature_configurations:

    configuration_data = predictions[
        predictions["feature_configuration"]
        == configuration_name
    ]

    # The constant baseline is identical across folds.

    for model_name, score_column in [

        ("Constant prevalence", "constant_score"),

        ("Month climatology", "month_climatology_score"),

        ("Logistic Regression", "logistic_score"),

        ("XGBoost", "xgboost_score"),

    ]:

        metrics = calculate_metrics(
            configuration_data["actual"],
            configuration_data[score_column]
        )

        point_results.append({

            "feature_configuration": configuration_name,

            "model": model_name,

            "average_precision": metrics[
                "average_precision"
            ],

            "roc_auc": metrics["roc_auc"],

        })

point_summary = pd.DataFrame(point_results)

print(
    point_summary.to_string(index=False)
)


# =========================================================
# 13. DAILY REGIONAL COMPARISON
# =========================================================

daily = (
    predictions
    .groupby(
        [
            "feature_configuration",
            "target_date",
        ]
    )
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

daily_results = []

print("\n========== DAILY REGIONAL COMPARISON ==========")

for configuration_name in feature_configurations:

    daily_configuration = daily[
        daily["feature_configuration"]
        == configuration_name
    ]

    for model_name, score_column in [

        ("Constant prevalence", "constant_score"),

        ("Month climatology", "month_climatology_score"),

        ("Logistic Regression", "logistic_score"),

        ("XGBoost", "xgboost_score"),

    ]:

        metrics = calculate_metrics(
            daily_configuration["actual"],
            daily_configuration[score_column]
        )

        daily_results.append({

            "feature_configuration": configuration_name,

            "model": model_name,

            "average_precision": metrics[
                "average_precision"
            ],

            "roc_auc": metrics["roc_auc"],

        })

daily_summary = pd.DataFrame(
    daily_results
)

print(
    daily_summary.to_string(index=False)
)


# =========================================================
# 14. CHECK LOCATION COVERAGE
# =========================================================

print("\n========== VALIDATION COVERAGE ==========")

for configuration_name in feature_configurations:

    subset = predictions[
        predictions["feature_configuration"]
        == configuration_name
    ]

    print("\n", configuration_name)

    print(
        "Evaluated locations:",
        subset["location"].nunique()
    )

    print(
        "Evaluated location-days:",
        len(subset)
    )

    print(
        "Positive location-days:",
        int(subset["actual"].sum())
    )

    date_coverage = (
        subset.groupby("target_date")["location"]
        .nunique()
    )

    print(
        "Dates with all 15 locations:",
        int((date_coverage == len(locations)).sum())
    )


# =========================================================
# 15. SAVE REPORTS
# =========================================================

predictions.to_csv(
    output_dir / "geographical_transfer_predictions.csv",
    index=False
)

location_metrics.to_csv(
    output_dir / "geographical_transfer_location_metrics.csv",
    index=False
)

point_summary.to_csv(
    output_dir / "geographical_transfer_point_summary.csv",
    index=False
)

daily.to_csv(
    output_dir / "geographical_transfer_daily_predictions.csv",
    index=False
)

daily_summary.to_csv(
    output_dir / "geographical_transfer_daily_summary.csv",
    index=False
)


# =========================================================
# 16. FINISH
# =========================================================

print("\n========== REPORTS SAVED ==========")

print(
    output_dir / "geographical_transfer_predictions.csv"
)

print(
    output_dir / "geographical_transfer_location_metrics.csv"
)

print(
    output_dir / "geographical_transfer_point_summary.csv"
)

print(
    output_dir / "geographical_transfer_daily_predictions.csv"
)

print(
    output_dir / "geographical_transfer_daily_summary.csv"
)

print("\n========== GEOGRAPHICAL TRANSFER COMPLETE ==========")
