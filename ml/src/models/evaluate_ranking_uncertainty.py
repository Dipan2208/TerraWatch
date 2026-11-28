
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)


warnings.filterwarnings("ignore")


# =========================================================
# 1. CONFIGURATION
# =========================================================

N_BOOTSTRAPS = 2000
BLOCK_LENGTH = 7
RANDOM_STATE = 42

CONFIDENCE_LEVEL = 0.95

project_root = Path(__file__).resolve().parents[3]

reports_dir = project_root / "ml" / "reports"
reports_dir.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. INPUT FILES
# =========================================================

input_files = {
    "unseen_point": (
        reports_dir / "unseen_location_predictions.csv"
    ),

    "unseen_daily": (
        reports_dir / "unseen_location_daily_predictions.csv"
    ),

    "geo_point": (
        reports_dir / "geographical_transfer_predictions.csv"
    ),

    "geo_daily": (
        reports_dir / "geographical_transfer_daily_predictions.csv"
    ),
}


for name, path in input_files.items():

    if not path.exists():

        raise FileNotFoundError(
            f"Required report not found: {path}"
        )


# =========================================================
# 3. MODEL SCORE COLUMNS
# =========================================================

SCORE_COLUMNS = {
    "Constant prevalence": "constant_score",

    "Month climatology": "month_climatology_score",

    "Logistic Regression": "logistic_score",

    "XGBoost": "xgboost_score",
}


# =========================================================
# 4. METRIC FUNCTION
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


# =========================================================
# 5. LOAD AND STANDARDISE DATA
# =========================================================

print("\n========== TERRAWATCH RANKING UNCERTAINTY ==========")

unseen_point = pd.read_csv(
    input_files["unseen_point"]
)

unseen_daily = pd.read_csv(
    input_files["unseen_daily"]
)

geo_point = pd.read_csv(
    input_files["geo_point"]
)

geo_daily = pd.read_csv(
    input_files["geo_daily"]
)


def prepare_dataset(data, dataset_name):

    required = [
        "target_date",
        "actual",
    ] + list(SCORE_COLUMNS.values())

    missing = [
        column
        for column in required
        if column not in data.columns
    ]

    if missing:

        raise ValueError(
            f"{dataset_name} is missing columns: {missing}"
        )

    result = data.copy()

    result["target_date"] = pd.to_datetime(
        result["target_date"]
    )

    result["actual"] = result["actual"].astype(int)

    if not result["actual"].isin([0, 1]).all():

        raise ValueError(
            f"{dataset_name} has non-binary target values."
        )

    for column in SCORE_COLUMNS.values():

        result[column] = pd.to_numeric(
            result[column],
            errors="coerce"
        )

        if result[column].isna().any():

            raise ValueError(
                f"{dataset_name} contains missing scores in {column}"
            )

    return result.sort_values(
        "target_date"
    ).reset_index(drop=True)


# =========================================================
# 6. VERIFY WEATHER-ONLY PREDICTION CONSISTENCY
# =========================================================

print("\n========== PREDICTION CONSISTENCY CHECK ==========")

geo_weather_point = geo_point[
    geo_point["feature_configuration"] == "Weather only"
].copy()

geo_weather_daily = geo_daily[
    geo_daily["feature_configuration"] == "Weather only"
].copy()

unseen_point_check = unseen_point.copy()
geo_point_check = geo_weather_point.copy()

unseen_point_check["target_date"] = pd.to_datetime(
    unseen_point_check["target_date"]
)

geo_point_check["target_date"] = pd.to_datetime(
    geo_point_check["target_date"]
)

merge_keys = ["location", "target_date"]

comparison = unseen_point_check[
    merge_keys + [
        "actual",
        "logistic_score",
        "xgboost_score",
    ]
].merge(
    geo_point_check[
        merge_keys + [
            "actual",
            "logistic_score",
            "xgboost_score",
        ]
    ],
    on=merge_keys,
    suffixes=("_unseen", "_geo"),
    validate="one_to_one"
)

if len(comparison) != len(unseen_point_check):

    print(
        "WARNING: Point prediction row counts do not match."
    )

else:

    logistic_difference = np.max(
        np.abs(
            comparison["logistic_score_unseen"]
            - comparison["logistic_score_geo"]
        )
    )

    xgb_difference = np.max(
        np.abs(
            comparison["xgboost_score_unseen"]
            - comparison["xgboost_score_geo"]
        )
    )

    labels_match = (
        comparison["actual_unseen"]
        == comparison["actual_geo"]
    ).all()

    print("Labels match:", labels_match)

    print(
        "Maximum Logistic score difference:",
        logistic_difference
    )

    print(
        "Maximum XGBoost score difference:",
        xgb_difference
    )

    if not labels_match:

        raise ValueError(
            "Weather-only prediction labels do not match."
        )


# =========================================================
# 7. BUILD EXPERIMENT DATASETS
# =========================================================

datasets = {}

# Primary unseen-location evaluation.

datasets["Unseen location - point level"] = prepare_dataset(
    unseen_point,
    "Unseen location point"
)

datasets["Unseen location - daily level"] = prepare_dataset(
    unseen_daily,
    "Unseen location daily"
)


# Geographical feature experiments.

configurations = [
    "Weather only",
    "Weather + geography",
    "Weather + geography interactions",
]

for configuration in configurations:

    point_subset = geo_point[
        geo_point["feature_configuration"] == configuration
    ].copy()

    daily_subset = geo_daily[
        geo_daily["feature_configuration"] == configuration
    ].copy()

    if point_subset.empty or daily_subset.empty:

        raise ValueError(
            f"Missing geographical configuration: {configuration}"
        )

    datasets[
        f"{configuration} - point level"
    ] = prepare_dataset(
        point_subset,
        f"{configuration} point"
    )

    datasets[
        f"{configuration} - daily level"
    ] = prepare_dataset(
        daily_subset,
        f"{configuration} daily"
    )


# =========================================================
# 8. DATASET VALIDATION
# =========================================================

print("\n========== DATASET VALIDATION ==========")

for dataset_name, data in datasets.items():

    positive_count = int(data["actual"].sum())

    date_count = data["target_date"].nunique()

    print("\n", dataset_name)

    print("Records:", len(data))

    print("Dates:", date_count)

    print("Positive records:", positive_count)

    if "point level" in dataset_name:

        duplicate_count = data.duplicated(
            ["location", "target_date"]
        ).sum()

        if duplicate_count > 0:

            raise ValueError(
                f"Duplicate location-date rows in {dataset_name}"
            )

        print("Duplicate location-date rows:", duplicate_count)


# =========================================================
# 9. MOVING-BLOCK BOOTSTRAP
# =========================================================

def generate_bootstrap_indices(
    number_of_dates,
    block_length,
    rng
):

    if number_of_dates < block_length:

        raise ValueError(
            "Number of dates is smaller than block length."
        )

    number_of_blocks = int(
        np.ceil(number_of_dates / block_length)
    )

    possible_starts = (
        number_of_dates - block_length + 1
    )

    starts = rng.integers(
        0,
        possible_starts,
        size=number_of_blocks
    )

    sampled_indices = []

    for start in starts:

        sampled_indices.extend(
            range(
                start,
                start + block_length
            )
        )

    return np.asarray(
        sampled_indices[:number_of_dates],
        dtype=int
    )


# =========================================================
# 10. BOOTSTRAP ONE DATASET
# =========================================================

def bootstrap_dataset(
    data,
    dataset_name,
    rng
):

    print("\n--------------------------------------------")

    print("BOOTSTRAPPING:", dataset_name)

    # Group all rows belonging to the same date.
    # This preserves all locations together.

    grouped = data.groupby(
        "target_date",
        sort=True
    )

    date_groups = list(
        grouped.indices.values()
    )

    number_of_dates = len(date_groups)

    if number_of_dates < BLOCK_LENGTH:

        raise ValueError(
            "Insufficient dates for block bootstrap."
        )

    y_true = data["actual"].to_numpy()

    score_arrays = {
        model_name: data[column].to_numpy()
        for model_name, column in SCORE_COLUMNS.items()
    }

    # Point estimates on the complete validation sample.

    point_estimates = {}

    for model_name, scores in score_arrays.items():

        point_estimates[model_name] = calculate_metrics(
            y_true,
            scores
        )

    # Store bootstrap results.

    bootstrap_values = {

        model_name: {
            "average_precision": [],
            "roc_auc": [],
        }

        for model_name in SCORE_COLUMNS
    }

    skipped_samples = 0

    for iteration in range(N_BOOTSTRAPS):

        sampled_date_indices = generate_bootstrap_indices(
            number_of_dates,
            BLOCK_LENGTH,
            rng
        )

        # Repeated dates are intentionally repeated in the
        # bootstrap sample. All rows from each sampled date
        # remain together.

        sampled_row_indices = np.concatenate(
            [
                date_groups[index]
                for index in sampled_date_indices
            ]
        )

        y_sample = y_true[sampled_row_indices]

        if len(np.unique(y_sample)) < 2:

            skipped_samples += 1

            continue

        for model_name, scores in score_arrays.items():

            sampled_scores = scores[
                sampled_row_indices
            ]

            metrics = calculate_metrics(
                y_sample,
                sampled_scores
            )

            bootstrap_values[model_name][
                "average_precision"
            ].append(
                metrics["average_precision"]
            )

            bootstrap_values[model_name][
                "roc_auc"
            ].append(
                metrics["roc_auc"]
            )

        if (iteration + 1) % 500 == 0:

            print(
                f"Completed {iteration + 1}/"
                f"{N_BOOTSTRAPS} bootstrap samples"
            )

    valid_samples = N_BOOTSTRAPS - skipped_samples

    print("Valid bootstrap samples:", valid_samples)

    print("Skipped samples:", skipped_samples)

    if valid_samples < 100:

        raise ValueError(
            f"Too few valid bootstrap samples for {dataset_name}"
        )

    # -----------------------------------------------------
    # CONFIDENCE INTERVALS
    # -----------------------------------------------------

    summary_rows = []

    lower_percentile = (
        (1 - CONFIDENCE_LEVEL) / 2
    ) * 100

    upper_percentile = (
        1 - (1 - CONFIDENCE_LEVEL) / 2
    ) * 100

    for model_name in SCORE_COLUMNS:

        for metric_name in [
            "average_precision",
            "roc_auc",
        ]:

            values = np.asarray(
                bootstrap_values[model_name][metric_name]
            )

            lower = np.percentile(
                values,
                lower_percentile
            )

            upper = np.percentile(
                values,
                upper_percentile
            )

            summary_rows.append({

                "dataset": dataset_name,

                "model": model_name,

                "metric": metric_name,

                "point_estimate": point_estimates[
                    model_name
                ][metric_name],

                "ci_lower": lower,

                "ci_upper": upper,

                "valid_bootstrap_samples": valid_samples,

                "skipped_bootstrap_samples": skipped_samples,

            })

    # -----------------------------------------------------
    # PAIRED MODEL DIFFERENCES
    # -----------------------------------------------------

    comparisons = [

        (
            "Logistic Regression",
            "Constant prevalence"
        ),

        (
            "Logistic Regression",
            "Month climatology"
        ),

        (
            "XGBoost",
            "Constant prevalence"
        ),

        (
            "XGBoost",
            "Month climatology"
        ),

        (
            "Logistic Regression",
            "XGBoost"
        ),

    ]

    difference_rows = []

    for model_a, model_b in comparisons:

        for metric_name in [
            "average_precision",
            "roc_auc",
        ]:

            values_a = np.asarray(
                bootstrap_values[model_a][metric_name]
            )

            values_b = np.asarray(
                bootstrap_values[model_b][metric_name]
            )

            differences = values_a - values_b

            lower = np.percentile(
                differences,
                lower_percentile
            )

            upper = np.percentile(
                differences,
                upper_percentile
            )

            point_difference = (
                point_estimates[model_a][metric_name]
                -
                point_estimates[model_b][metric_name]
            )

            difference_rows.append({

                "dataset": dataset_name,

                "comparison": (
                    f"{model_a} minus {model_b}"
                ),

                "metric": metric_name,

                "point_difference": point_difference,

                "ci_lower": lower,

                "ci_upper": upper,

                "valid_bootstrap_samples": valid_samples,

            })

    return summary_rows, difference_rows


# =========================================================
# 11. RUN ALL BOOTSTRAP EXPERIMENTS
# =========================================================

rng = np.random.default_rng(
    RANDOM_STATE
)

all_summary_rows = []

all_difference_rows = []

print("\n========== STARTING BLOCK BOOTSTRAP ==========")

print("Bootstrap samples:", N_BOOTSTRAPS)

print("Block length:", BLOCK_LENGTH, "days")

print("Confidence level:", CONFIDENCE_LEVEL)

for dataset_name, data in datasets.items():

    summary_rows, difference_rows = bootstrap_dataset(
        data,
        dataset_name,
        rng
    )

    all_summary_rows.extend(summary_rows)

    all_difference_rows.extend(difference_rows)


# =========================================================
# 12. CREATE REPORT TABLES
# =========================================================

summary_df = pd.DataFrame(
    all_summary_rows
)

differences_df = pd.DataFrame(
    all_difference_rows
)


# =========================================================
# 13. PRINT PRIMARY RESULTS
# =========================================================

print("\n========== PRIMARY MODEL CONFIDENCE INTERVALS ==========")

primary_datasets = [
    "Unseen location - point level",
    "Unseen location - daily level",
]

primary_summary = summary_df[
    summary_df["dataset"].isin(primary_datasets)
]

print(
    primary_summary.to_string(index=False)
)


print("\n========== PAIRED PERFORMANCE DIFFERENCES ==========")

primary_differences = differences_df[
    differences_df["dataset"].isin(primary_datasets)
]

print(
    primary_differences.to_string(index=False)
)


# =========================================================
# 14. GEOGRAPHICAL FEATURE EFFECTS
# =========================================================

print("\n========== GEOGRAPHICAL FEATURE RESULTS ==========")

geo_datasets = [
    name
    for name in datasets
    if name.startswith("Weather")
]

geo_summary = summary_df[
    summary_df["dataset"].isin(geo_datasets)
]

print(
    geo_summary.to_string(index=False)
)


# =========================================================
# 15. SAVE REPORTS
# =========================================================

summary_file = (
    reports_dir
    / "ranking_uncertainty_confidence_intervals.csv"
)

differences_file = (
    reports_dir
    / "ranking_uncertainty_paired_differences.csv"
)

summary_df.to_csv(
    summary_file,
    index=False
)

differences_df.to_csv(
    differences_file,
    index=False
)


# =========================================================
# 16. FINAL SUMMARY
# =========================================================

print("\n========== REPORTS SAVED ==========")

print(summary_file)

print(differences_file)

print("\n========== EXPERIMENT SETTINGS ==========")

print("Bootstrap samples:", N_BOOTSTRAPS)

print("Block length:", BLOCK_LENGTH)

print("Random state:", RANDOM_STATE)

print(
    "Confidence level:",
    CONFIDENCE_LEVEL
)

print("\n========== RANKING UNCERTAINTY AUDIT COMPLETE ==========")
