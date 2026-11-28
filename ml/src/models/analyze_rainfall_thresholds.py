
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    precision_recall_curve,
    average_precision_score
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

project_root = Path(__file__).resolve().parents[3]

input_file = (
    project_root / "ml" / "data" / "processed"
    / "andhra_pradesh_model_dataset.csv"
)

report_dir = project_root / "ml" / "reports"
report_dir.mkdir(parents=True, exist_ok=True)

threshold_file = report_dir / "threshold_analysis.csv"
curve_file = report_dir / "precision_recall_curve.png"

# ==========================================
# 2. LOAD DATA
# ==========================================

df = pd.read_csv(
    input_file,
    parse_dates=["prediction_date"]
)

target = "target_heavy_rainfall"

numeric_features = [
    "rainfall_previous_day",
    "rainfall_previous_3_days",
    "rainfall_previous_7_days",
    "temperature_previous_day",
    "temperature_previous_3_day_avg",
    "humidity_previous_day",
    "wind_previous_day",
    "month",
    "day_of_year",
]

categorical_features = ["location"]

features = numeric_features + categorical_features

# ==========================================
# 3. CHRONOLOGICAL SPLIT
# ==========================================

# Convert target_date into datetime
df["target_date"] = pd.to_datetime(df["target_date"])

# Split according to the date of the event being predicted
train_df = df[df["target_date"].dt.year <= 2021].copy()

validation_df = df[
    df["target_date"].dt.year.between(2022, 2023)
].copy()

test_df = df[
    df["target_date"].dt.year.between(2024, 2025)
].copy()

print("\n--- CORRECTED TEMPORAL SPLIT ---")

for name, split in [
    ("Train", train_df),
    ("Validation", validation_df),
    ("Test", test_df)
]:
    print(f"\n{name}:")
    print("Records:", len(split))
    print("Target date range:",
          split["target_date"].min(),
          "to",
          split["target_date"].max())
    print("Heavy-rain cases:",
          int(split["target_heavy_rainfall"].sum()))

X_train = train_df[features]
y_train = train_df[target]

X_val = validation_df[features]
y_val = validation_df[target]

# ==========================================
# 4. BUILD LOGISTIC REGRESSION PIPELINE
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric_features
        ),
        (
            "location",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

model = Pipeline([
    ("preprocessing", preprocessor),
    (
        "classifier",
        LogisticRegression(
            class_weight="balanced",
            max_iter=3000,
            random_state=42
        )
    )
])

# ==========================================
# 5. TRAIN AND PREDICT
# ==========================================

print("\n--- TERRAWATCH THRESHOLD ANALYSIS ---")

model.fit(X_train, y_train)

probabilities = model.predict_proba(X_val)[:, 1]

print("Validation records:", len(y_val))
print("Actual heavy-rainfall cases:", int(y_val.sum()))

ap = average_precision_score(y_val, probabilities)

print("Average Precision:", round(ap, 5))

# ==========================================
# 6. TEST DIFFERENT THRESHOLDS
# ==========================================

thresholds = [
    0.50,
    0.40,
    0.30,
    0.20,
    0.15,
    0.10,
    0.075,
    0.05,
    0.025,
    0.01,
    0.005
]

results = []

for threshold in thresholds:

    predictions = (
        probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_val,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        predictions,
        zero_division=0
    )

    true_positives = int(
        ((predictions == 1) & (y_val.to_numpy() == 1)).sum()
    )

    false_positives = int(
        ((predictions == 1) & (y_val.to_numpy() == 0)).sum()
    )

    false_negatives = int(
        ((predictions == 0) & (y_val.to_numpy() == 1)).sum()
    )

    results.append({
        "threshold": threshold,
        "predicted_positive": int(predictions.sum()),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "f1": f1
    })

results_df = pd.DataFrame(results)

print("\n--- THRESHOLD COMPARISON ---")
print(results_df.round(4).to_string(index=False))

# ==========================================
# 7. FIND BEST F1 THRESHOLD ON VALIDATION
# ==========================================

best_row = results_df.loc[
    results_df["f1"].idxmax()
]

print("\n--- BEST THRESHOLD AMONG TESTED VALUES ---")
print(best_row.to_string())

# ==========================================
# 8. PRECISION-RECALL CURVE
# ==========================================

precision_values, recall_values, curve_thresholds = (
    precision_recall_curve(y_val, probabilities)
)

plt.figure(figsize=(9, 6))

plt.plot(
    recall_values,
    precision_values,
    label=f"Logistic Regression (AP = {ap:.4f})"
)

plt.axhline(
    y=y_val.mean(),
    linestyle="--",
    label="Positive class prevalence"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("TerraWatch - Precision Recall Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(curve_file, dpi=300)
plt.close()

# ==========================================
# 9. SAVE RESULTS
# ==========================================

results_df.to_csv(threshold_file, index=False)

print("\nThreshold analysis completed!")
print("Threshold report:", threshold_file)
print("PR curve:", curve_file)

print("\nNOTE:")
print("Thresholds are being explored on validation data.")
print("Do not interpret the best validation threshold as")
print("unbiased final model performance.")
