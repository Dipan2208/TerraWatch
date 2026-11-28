
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score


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

OUTPUT_PATH = (
    PROJECT_ROOT
    / "ml"
    / "reports"
    / "final_holdout_bootstrap_uncertainty.csv"
)

TRAIN_END = "2019-12-31"

N_BOOTSTRAP = 2000
BLOCK_LENGTHS = [3, 7, 14, 30]
RANDOM_SEED = 42


def moving_block_sample_indices(n, block_length, rng):

    sampled_indices = []

    number_of_blocks = int(np.ceil(n / block_length))

    for _ in range(number_of_blocks):

        start = rng.integers(
            0,
            n - block_length + 1,
        )

        block = np.arange(
            start,
            start + block_length,
        )

        sampled_indices.extend(block)

    return np.asarray(sampled_indices[:n])


def main():

    print(
        "\n========== FINAL HOLDOUT BOOTSTRAP UNCERTAINTY =========="
    )

    source = pd.read_csv(DATA_PATH)
    predictions = pd.read_csv(PREDICTIONS_PATH)

    source["target_date"] = pd.to_datetime(
        source["target_date"]
    )

    predictions["target_date"] = pd.to_datetime(
        predictions["target_date"]
    )

    # Reconstruct the historical regional daily event labels.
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

    # Use training period only for monthly climatology.
    training_daily = historical_daily[
        historical_daily["target_date"]
        <= pd.Timestamp(TRAIN_END)
    ].copy()

    training_daily["month"] = (
        training_daily["target_date"].dt.month
    )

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

    predictions["monthly_score"] = (
        predictions["month"].map(monthly_scores)
    )

    predictions = predictions.sort_values(
        "target_date"
    ).reset_index(drop=True)

    if predictions["monthly_score"].isna().any():
        raise ValueError(
            "Missing monthly climatology scores."
        )

    y = predictions["actual_daily_event"].to_numpy(
        dtype=int
    )

    model_scores = predictions[
        "daily_risk_score"
    ].to_numpy(dtype=float)

    baseline_scores = predictions[
        "monthly_score"
    ].to_numpy(dtype=float)

    n = len(y)

    observed_model_ap = average_precision_score(
        y,
        model_scores,
    )

    observed_baseline_ap = average_precision_score(
        y,
        baseline_scores,
    )

    observed_difference = (
        observed_model_ap - observed_baseline_ap
    )

    print("Test dates:", n)
    print("Positive event days:", int(y.sum()))
    print("Bootstrap repetitions:", N_BOOTSTRAP)

    print("\nObserved model AP:", observed_model_ap)
    print("Observed climatology AP:", observed_baseline_ap)
    print("Observed AP difference:", observed_difference)

    rng = np.random.default_rng(RANDOM_SEED)

    results = []

    for block_length in BLOCK_LENGTHS:

        differences = []

        for _ in range(N_BOOTSTRAP):

            indices = moving_block_sample_indices(
                n,
                block_length,
                rng,
            )

            y_sample = y[indices]

            # AP is undefined if a resample contains no positives.
            if y_sample.sum() == 0:
                continue

            model_ap = average_precision_score(
                y_sample,
                model_scores[indices],
            )

            baseline_ap = average_precision_score(
                y_sample,
                baseline_scores[indices],
            )

            differences.append(
                model_ap - baseline_ap
            )

        differences = np.asarray(differences)

        if len(differences) == 0:
            raise RuntimeError(
                f"No valid bootstrap samples for block {block_length}."
            )

        lower = np.percentile(
            differences,
            2.5,
        )

        upper = np.percentile(
            differences,
            97.5,
        )

        probability_positive = np.mean(
            differences > 0
        )

        results.append(
            {
                "block_length_days": block_length,
                "bootstrap_repetitions": len(differences),
                "observed_ap_difference": observed_difference,
                "ci_lower_95": lower,
                "ci_upper_95": upper,
                "fraction_model_ap_higher": probability_positive,
                "median_bootstrap_difference": np.median(
                    differences
                ),
            }
        )

        print(
            f"\nBlock length: {block_length} days"
        )

        print(
            f"95% CI: [{lower:.6f}, {upper:.6f}]"
        )

        print(
            "Fraction of positive differences:",
            round(probability_positive, 4),
        )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("\n========== BOOTSTRAP SUMMARY ==========")

    print(
        results_df.to_string(index=False)
    )

    print("\nSaved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
