
import pandas as pd
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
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

report_file = report_dir / "baseline_validation_results.csv"

# ==========================================
# 2. LOAD DATA
# ==========================================

df = pd.read_csv(input_file, parse_dates=["prediction_date"])

target_column = "target_heavy_rainfall"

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

feature_columns = numeric_features + categorical_features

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

X_train = train_df[feature_columns]
y_train = train_df[target_column]

X_val = validation_df[feature_columns]
y_val = validation_df[target_column]

print("\n--- TERRAWATCH BASELINE ML EXPERIMENT ---")
print("Training records:", len(train_df))
print("Training positive cases:", int(y_train.sum()))
print("Validation records:", len(validation_df))
print("Validation positive cases:", int(y_val.sum()))

# ==========================================
# 4. PREPROCESSING
# ==========================================

# Logistic Regression: scale numerical features.
logistic_preprocessor = ColumnTransformer(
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

# Random Forest: scaling is not necessary.
tree_preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            SimpleImputer(strategy="median"),
            numeric_features
        ),
        (
            "location",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

# ==========================================
# 5. DEFINE MODELS
# ==========================================

models = {
    "Logistic Regression": Pipeline([
        ("preprocessing", logistic_preprocessor),
        (
            "classifier",
            LogisticRegression(
                class_weight="balanced",
                max_iter=3000,
                random_state=42
            )
        )
    ]),

    "Random Forest": Pipeline([
        ("preprocessing", tree_preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=400,
                max_depth=12,
                min_samples_leaf=5,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1
            )
        )
    ])
}

# ==========================================
# 6. EVALUATION FUNCTION
# ==========================================

def evaluate_model(name, y_true, probabilities):

    predictions = (probabilities >= 0.5).astype(int)

    precision = precision_score(
        y_true, predictions, zero_division=0
    )

    recall = recall_score(
        y_true, predictions, zero_division=0
    )

    f1 = f1_score(
        y_true, predictions, zero_division=0
    )

    average_precision = average_precision_score(
        y_true, probabilities
    )

    roc_auc = roc_auc_score(
        y_true, probabilities
    )

    matrix = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    )

    print(f"\n{name}")
    print("-" * 45)
    print("Average Precision (PR-AUC):", round(average_precision, 4))
    print("ROC-AUC:", round(roc_auc, 4))
    print("Precision at threshold 0.5:", round(precision, 4))
    print("Recall at threshold 0.5:", round(recall, 4))
    print("F1-score at threshold 0.5:", round(f1, 4))
    print("Predicted positive cases:", int(predictions.sum()))
    print("Confusion matrix:")
    print(matrix)

    return {
        "model": name,
        "average_precision": average_precision,
        "roc_auc": roc_auc,
        "precision_at_0.5": precision,
        "recall_at_0.5": recall,
        "f1_at_0.5": f1,
        "predicted_positive": int(predictions.sum())
    }

# ==========================================
# 7. DUMMY BASELINE
# ==========================================

print("\n--- MODEL 1: DUMMY CLASSIFIER ---")

dummy = DummyClassifier(strategy="prior")
dummy.fit(X_train, y_train)

dummy_probabilities = dummy.predict_proba(X_val)[:, 1]

results = []

results.append(
    evaluate_model(
        "Dummy Classifier",
        y_val,
        dummy_probabilities
    )
)

# ==========================================
# 8. TRAIN AND EVALUATE ML MODELS
# ==========================================

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, 1]

    results.append(
        evaluate_model(
            name,
            y_val,
            probabilities
        )
    )

# ==========================================
# 9. SAVE VALIDATION RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "average_precision",
    ascending=False
)

results_df.to_csv(report_file, index=False)

print("\n--- VALIDATION MODEL COMPARISON ---")
print(results_df.to_string(index=False))

print("\nBaseline experiment completed!")
print("Results saved at:")
print(report_file)

print("\nNOTE:")
print("The test dataset has NOT been evaluated yet.")
print("Threshold 0.5 is a diagnostic baseline, not an")
print("optimized operational decision threshold.")
