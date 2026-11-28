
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

N_BOOTSTRAPS = 500

BLOCK_LENGTHS = [3, 7, 14, 30]

RANDOM_STATE = 42

CONFIDENCE_LEVEL = 0.95

project_root = Path(__file__).resolve().parents[3]

reports_dir = project_root / "ml" / "reports"
reports_dir.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. INPUT FILES
# =========================================================

point_file = (
    reports_dir
    / "geographical_transfer_predictions.csv"
)

daily_file = (
    reports_dir
    / "geographical_transfer_daily_predictions.csv"
)

for path in [point_file, daily_file]:

    if not path.exists():

        raise FileNotFoundError(
            f"Required file not found: {path}"
        )


# =========================================================
# 3. MODEL CONFIGURATIONS
# =========================================================

FEATURE_CONFIGURATIONS = [
    "Weather only",
    "Weather + geography",
    "Weather + geography interactions",
]

MODEL_COLUMNS = {
    "Constant prevalence": "constant_score",
    "Month climatology": "month_climatology_score",
    "Logistic Regression": "logistic_score",
    "XGBoost": "xgboost_score",
}

MODELS = [
    "Constant prevalence",
    "Month climatology",
    "Logistic Regression",
    "XGBoost",
]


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
# 5. LOAD DATA
# =========================================================

print("\n========== TERRAWATCH BLOCK SENSITIVITY AUDIT ==========")

point_data = pd.read_csv(point_file)

daily_data = pd.read_csv(daily_file)


# =========================================================
# 6. PREPARE DATASETS
# =========================================================

def prepare_configuration(data, configuration, level):

    subset = data[
        data["feature_configuration"] == configuration
    ].copy()

    if subset.empty:

        raise ValueError(
            f"Missing configuration: {configuration}"
        )

    required_columns = [
        "target_date",
        "actual",
    ] + list(MODEL_COLUMNS.values())

    if level == "point":

        required_columns.append("location")

    missing = [
        column
        for column in required_columns
        if column not in subset.columns
    ]

    if missing:

        raise ValueError(
            f"{configuration} is missing columns: {missing}"
        )

    subset["target_date"] = pd.to_datetime(
        subset["target_date"]
    )

    subset["actual"] = subset["actual"].astype(int)

    if not subset["actual"].isin([0, 1]).all():

        raise ValueError(
            f"Invalid labels in {configuration}"
        )

    for column in MODEL_COLUMNS.values():

        subset[column] = pd.to_numeric(
            subset[column],
            errors="coerce"
        )

        if subset[column].isna().any():

            raise ValueError(
                f"Missing scores in {configuration}: {column}"
            )

    sort_columns = ["target_date"]

    if level == "point":

        sort_columns.append("location")

    subset = subset.sort_values(
        sort_columns
    ).reset_index(drop=True)

    return subset


datasets = {
    "point": {},
    "daily": {},
}

for configuration in FEATURE_CONFIGURATIONS:

    datasets["point"][configuration] = prepare_configuration(
        point_data,
        configuration,
        "point"
    )

    datasets["daily"][configuration] = prepare_configuration(
        daily_data,
        configuration,
        "daily"
    )


# =========================================================
# 7. VALIDATE IDENTICAL DATE PANELS
# =========================================================

print("\n========== DATE PANEL VALIDATION ==========")

for level in ["point", "daily"]:

    reference = datasets[level]["Weather only"]

    reference_dates = np.sort(
        reference["target_date"].unique()
    )

    reference_labels = (
        reference.groupby("target_date")["actual"]
        .max()
        .reindex(reference_dates)
        .to_numpy()
    )

    print(f"\nEvaluation level: {level}")

    for configuration in FEATURE_CONFIGURATIONS:

        data = datasets[level][configuration]

        current_dates = np.sort(
            data["target_date"].unique()
        )

        current_labels = (
            data.groupby("target_date")["actual"]
            .max()
            .reindex(current_dates)
            .to_numpy()
        )

        if not np.array_equal(
            reference_dates,
            current_dates
        ):

            raise ValueError(
                f"Date mismatch in {level}: {configuration}"
            )

        if not np.array_equal(
            reference_labels,
            current_labels
        ):

            raise ValueError(
                f"Label mismatch in {level}: {configuration}"
            )

        if level == "point":

            counts = data.groupby(
                "target_date"
            ).size()

            if not (counts == 15).all():

                raise ValueError(
                    f"Expected 15 locations per date in {configuration}"
                )

        else:

            counts = data.groupby(
                "target_date"
            ).size()

            if not (counts == 1).all():

                raise ValueError(
                    f"Expected one daily row per date in {configuration}"
                )

        print(
            configuration,
            "| rows:", len(data),
            "| dates:", len(current_dates),
            "| positives:", int(data["actual"].sum())
        )


# =========================================================
# 8. BUILD DATE GROUPS
# =========================================================

date_groups = {}

date_arrays = {}

for level in ["point", "daily"]:

    reference = datasets[level]["Weather only"]

    date_arrays[level] = np.sort(
        reference["target_date"].unique()
    )

    for configuration in FEATURE_CONFIGURATIONS:

        data = datasets[level][configuration]

        groups = list(
            data.groupby(
                "target_date",
                sort=True
            ).indices.values()
        )

        date_groups[(level, configuration)] = groups


# =========================================================
# 9. MOVING-BLOCK SAMPLER
# =========================================================

def generate_block_sample(
    number_of_dates,
    block_length,
    rng
):

    if block_length > number_of_dates:

        raise ValueError(
            "Block length exceeds number of dates."
        )

    number_of_blocks = int(
        np.ceil(number_of_dates / block_length)
    )

    maximum_start = (
        number_of_dates - block_length
    )

    starts = rng.integers(
        0,
        maximum_start + 1,
        size=number_of_blocks
    )

    sampled_dates = []

    for start in starts:

        sampled_dates.extend(
            range(
                start,
                start + block_length
            )
        )

    return np.asarray(
        sampled_dates[:number_of_dates],
        dtype=int
    )


# =========================================================
# 10. BUILD MODEL SCORE ARRAYS
# =========================================================

score_arrays = {}

label_arrays = {}

for level in ["point", "daily"]:

    for configuration in FEATURE_CONFIGURATIONS:

        data = datasets[level][configuration]

        score_arrays[(level, configuration)] = {

            model: data[column].to_numpy()

            for model, column in MODEL_COLUMNS.items()

        }

        label_arrays[(level, configuration)] = (
            data["actual"].to_numpy()
        )


# =========================================================
# 11. BOOTSTRAP EXPERIMENT
# =========================================================

rng = np.random.default_rng(
    RANDOM_STATE
)

summary_rows = []

difference_rows = []

print("\n========== STARTING SENSITIVITY EXPERIMENT ==========")

print("Bootstrap samples:", N_BOOTSTRAPS)

print("Block lengths:", BLOCK_LENGTHS)


for level in ["point", "daily"]:

    number_of_dates = len(
        date_arrays[level]
    )

    print("\n============================================")

    print("EVALUATION LEVEL:", level)

    print("Number of dates:", number_of_dates)

    for block_length in BLOCK_LENGTHS:

        print("\n--------------------------------------------")

        print(
            f"BLOCK LENGTH: {block_length} DAYS"
        )

        # All configurations use the same sampled dates.

        bootstrap_metrics = {

            configuration: {

                model: {
                    "average_precision": [],
                    "roc_auc": [],
                }

                for model in MODELS

            }

            for configuration in FEATURE_CONFIGURATIONS
        }

        within_comparisons = []

        for configuration in FEATURE_CONFIGURATIONS:

            within_comparisons.extend([

                (
                    configuration,
                    "Logistic Regression",
                    "Constant prevalence"
                ),

                (
                    configuration,
                    "Logistic Regression",
                    "Month climatology"
                ),

                (
                    configuration,
                    "XGBoost",
                    "Constant prevalence"
                ),

                (
                    configuration,
                    "XGBoost",
                    "Month climatology"
                ),

                (
                    configuration,
                    "Logistic Regression",
                    "XGBoost"
                ),

            ])

        cross_comparisons = []

        for model in [
            "Logistic Regression",
            "XGBoost",
        ]:

            cross_comparisons.extend([

                (
                    "Weather only",
                    model,
                    "Weather + geography"
                ),

                (
                    "Weather only",
                    model,
                    "Weather + geography interactions"
                ),

            ])

        all_comparisons = (
            within_comparisons + cross_comparisons
        )

        bootstrap_differences = {

            (configuration, model_a, model_b, metric): []

            for configuration, model_a, model_b in all_comparisons

            for metric in [
                "average_precision",
                "roc_auc",
            ]

        }

        skipped_samples = 0

        # -------------------------------------------------
        # RESAMPLING LOOP
        # -------------------------------------------------

        for iteration in range(N_BOOTSTRAPS):

            sampled_date_indices = generate_block_sample(
                number_of_dates,
                block_length,
                rng
            )

            # One shared date sample for every configuration.

            sampled_rows = {}

            for configuration in FEATURE_CONFIGURATIONS:

                groups = date_groups[
                    (level, configuration)
                ]

                sampled_rows[configuration] = np.concatenate(
                    [
                        groups[index]
                        for index in sampled_date_indices
                    ]
                )

            # Labels are identical across configurations,
            # so use the weather-only configuration.

            reference_rows = sampled_rows["Weather only"]

            y_sample = label_arrays[
                (level, "Weather only")
            ][reference_rows]

            if len(np.unique(y_sample)) < 2:

                skipped_samples += 1

                continue

            current_metrics = {}

            # Calculate all model metrics.

            for configuration in FEATURE_CONFIGURATIONS:

                row_indices = sampled_rows[configuration]

                current_labels = label_arrays[
                    (level, configuration)
                ][row_indices]

                if not np.array_equal(
                    current_labels,
                    y_sample
                ):

                    raise ValueError(
                        "Bootstrap labels differ across configurations."
                    )

                current_metrics[configuration] = {}

                for model in MODELS:

                    scores = score_arrays[
                        (level, configuration)
                    ][model][row_indices]

                    metrics = calculate_metrics(
                        y_sample,
                        scores
                    )

                    current_metrics[configuration][model] = metrics

                    for metric_name in [
                        "average_precision",
                        "roc_auc",
                    ]:

                        bootstrap_metrics[
                            configuration
                        ][model][metric_name].append(
                            metrics[metric_name]
                        )

            # Calculate paired differences using
            # the exact same sampled dates.
            # -------------------------------------------------
            # WITHIN-CONFIGURATION PAIRED DIFFERENCES
            # -------------------------------------------------

            for configuration, model_a, model_b in within_comparisons:

                for metric_name in [
                    "average_precision",
                    "roc_auc",
                ]:

                    value_a = current_metrics[
                        configuration
                    ][model_a][metric_name]

                    value_b = current_metrics[
                        configuration
                    ][model_b][metric_name]

                    bootstrap_differences[
                        (
                            configuration,
                            model_a,
                            model_b,
                            metric_name
                        )
                    ].append(value_a - value_b)

            # -------------------------------------------------
            # CROSS-CONFIGURATION PAIRED DIFFERENCES
            # -------------------------------------------------

            for configuration, model, alternative in cross_comparisons:

                for metric_name in [
                    "average_precision",
                    "roc_auc",
                ]:

                    value_weather_only = current_metrics[
                        "Weather only"
                    ][model][metric_name]

                    value_alternative = current_metrics[
                        alternative
                    ][model][metric_name]

                    bootstrap_differences[
                        (
                            configuration,
                            model,
                            alternative,
                            metric_name
                        )
                    ].append(
                        value_weather_only - value_alternative
                    )

            if (iteration + 1) % 100 == 0:

                print(
                    f"Completed {iteration + 1}/"
                    f"{N_BOOTSTRAPS}"
                )

        valid_samples = (
            N_BOOTSTRAPS - skipped_samples
        )

        print("Valid samples:", valid_samples)

        print("Skipped samples:", skipped_samples)

        if valid_samples < 100:

            raise ValueError(
                "Too few valid bootstrap samples."
            )

        # -------------------------------------------------
        # POINT ESTIMATES
        # -------------------------------------------------

        point_estimates = {}

        for configuration in FEATURE_CONFIGURATIONS:

            data = datasets[level][configuration]

            y_true = data["actual"].to_numpy()

            point_estimates[configuration] = {}

            for model in MODELS:

                scores = score_arrays[
                    (level, configuration)
                ][model]

                point_estimates[
                    configuration
                ][model] = calculate_metrics(
                    y_true,
                    scores
                )

        # -------------------------------------------------
        # CONFIDENCE INTERVALS
        # -------------------------------------------------

        lower_percentile = (
            (1 - CONFIDENCE_LEVEL) / 2
        ) * 100

        upper_percentile = (
            1 - (1 - CONFIDENCE_LEVEL) / 2
        ) * 100

        for configuration in FEATURE_CONFIGURATIONS:

            for model in MODELS:

                for metric_name in [
                    "average_precision",
                    "roc_auc",
                ]:

                    values = np.asarray(
                        bootstrap_metrics[
                            configuration
                        ][model][metric_name]
                    )

                    summary_rows.append({

                        "level": level,

                        "block_length_days": block_length,

                        "configuration": configuration,

                        "model": model,

                        "metric": metric_name,

                        "point_estimate": point_estimates[
                            configuration
                        ][model][metric_name],

                        "ci_lower": np.percentile(
                            values,
                            lower_percentile
                        ),

                        "ci_upper": np.percentile(
                            values,
                            upper_percentile
                        ),

                        "valid_samples": valid_samples,

                        "skipped_samples": skipped_samples,

                    })

        # -------------------------------------------------
        # PAIRED DIFFERENCE CONFIDENCE INTERVALS
        # -------------------------------------------------

        for key, values_list in bootstrap_differences.items():

            configuration, model_a, model_b, metric_name = key

            values = np.asarray(values_list)

            # Cross-configuration comparisons have
            # their own reference configuration.

            if model_b in FEATURE_CONFIGURATIONS:

                point_difference = (
                    point_estimates["Weather only"][
                        model_a
                    ][metric_name]
                    -
                    point_estimates[model_b][
                        model_a
                    ][metric_name]
                )

                comparison_name = (
                    f"{model_a}: Weather only minus {model_b}"
                )

            else:

                point_difference = (
                    point_estimates[configuration][
                        model_a
                    ][metric_name]
                    -
                    point_estimates[configuration][
                        model_b
                    ][metric_name]
                )

                comparison_name = (
                    f"{model_a} minus {model_b}"
                )

            difference_rows.append({

                "level": level,

                "block_length_days": block_length,

                "configuration": configuration,

                "comparison": comparison_name,

                "metric": metric_name,

                "point_difference": point_difference,

                "ci_lower": np.percentile(
                    values,
                    lower_percentile
                ),

                "ci_upper": np.percentile(
                    values,
                    upper_percentile
                ),

                "valid_samples": len(values),

            })


# =========================================================
# 12. SAVE RESULTS
# =========================================================

summary_df = pd.DataFrame(
    summary_rows
)

differences_df = pd.DataFrame(
    difference_rows
)

summary_file = (
    reports_dir
    / "block_bootstrap_sensitivity_summary.csv"
)

differences_file = (
    reports_dir
    / "block_bootstrap_sensitivity_differences.csv"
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
# 13. PRINT IMPORTANT RESULTS
# =========================================================

print("\n========== WEATHER-ONLY MODEL SENSITIVITY ==========")

weather_only_results = summary_df[
    summary_df["configuration"] == "Weather only"
]

print(
    weather_only_results.to_string(index=False)
)


print("\n========== PAIRED MODEL COMPARISONS ==========")

important_comparisons = differences_df[
    differences_df["comparison"].str.contains(
        "Logistic Regression minus Month climatology"
        "|XGBoost minus Month climatology"
        "|Logistic Regression: Weather only"
        "|XGBoost: Weather only",
        regex=True
    )
]

print(
    important_comparisons.to_string(index=False)
)


# =========================================================
# 14. FINAL REPORT
# =========================================================

print("\n========== REPORTS SAVED ==========")

print(summary_file)

print(differences_file)

print("\nBlock lengths:", BLOCK_LENGTHS)

print("Bootstrap samples:", N_BOOTSTRAPS)

print("Random state:", RANDOM_STATE)

print("\n========== BLOCK SENSITIVITY AUDIT COMPLETE ==========")
