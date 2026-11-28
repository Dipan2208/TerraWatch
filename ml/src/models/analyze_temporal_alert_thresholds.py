
from pathlib import Path

import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


# ==========================================
# 1. PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[3]

INPUT_PATH = (
    ROOT / "ml" / "reports"
    / "temporal_calibration_predictions.csv"
)

OUTPUT_DIR = ROOT / "ml" / "reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD VALIDATION PREDICTIONS
# ==========================================

df = pd.read_csv(INPUT_PATH)

actual = df["actual"].astype(int)

model_columns = [
    "balanced_logistic",
    "balanced_logistic_plus_sigmoid",
    "balanced_logistic_plus_isotonic",
    "unweighted_logistic",
    "unweighted_logistic_plus_sigmoid",
    "unweighted_logistic_plus_isotonic",
]

thresholds = [
    0.001,
    0.002,
    0.003,
    0.005,
    0.0075,
    0.01,
    0.015,
    0.02,
    0.025,
    0.05,
]

rows = []


# ==========================================
# 3. THRESHOLD ANALYSIS
# ==========================================

for model_name in model_columns:

    probabilities = df[model_name]

    print(f"\nAnalyzing: {model_name}")

    for threshold in thresholds:

        predicted = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            actual,
            predicted,
            labels=[0, 1],
        ).ravel()

        precision = precision_score(
            actual,
            predicted,
            zero_division=0,
        )

        recall = recall_score(
            actual,
            predicted,
            zero_division=0,
        )

        f1 = f1_score(
            actual,
            predicted,
            zero_division=0,
        )

        rows.append({
            "model": model_name,
            "threshold": threshold,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "true_negatives": tn,
            "alerts_generated": int(predicted.sum()),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })


# ==========================================
# 4. SAVE RESULTS
# ==========================================

results = pd.DataFrame(rows)

results.to_csv(
    OUTPUT_DIR / "temporal_alert_threshold_analysis.csv",
    index=False,
)


# ==========================================
# 5. BASELINE COMPARISON
# ==========================================

prevalence = actual.mean()

baseline_brier = prevalence * (1 - prevalence)

print("\n--- VALIDATION BASELINE ---")
print("Validation records:", len(actual))
print("Actual positive events:", int(actual.sum()))
print("Positive prevalence:", round(prevalence, 6))
print("Constant-prevalence Brier:", round(baseline_brier, 6))


# ==========================================
# 6. PRINT IMPORTANT MODEL RESULTS
# ==========================================

for model_name in model_columns:

    subset = results[
        results["model"] == model_name
    ].copy()

    print(f"\n--- {model_name.upper()} ---")

    print(
        subset[
            [
                "threshold",
                "alerts_generated",
                "true_positives",
                "false_positives",
                "false_negatives",
                "precision",
                "recall",
            ]
        ].to_string(index=False)
    )


print("\nThreshold analysis completed.")
print("Report saved:")
print("ml/reports/temporal_alert_threshold_analysis.csv")
