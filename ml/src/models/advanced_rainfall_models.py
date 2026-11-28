
import pandas as pd
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

project_root = Path(__file__).resolve().parents[3]

input_file = (
    project_root
    / "ml"
    / "data"
    / "processed"
    / "andhra_pradesh_advanced_model_dataset.csv"
)

report_dir = project_root / "ml" / "reports"
report_dir.mkdir(parents=True, exist_ok=True)

results_file = report_dir / "advanced_model_validation_results.csv"


# ==========================================
# 2. LOAD DATA
# ==========================================

print("\n--- TERRAWATCH ADVANCED ML EXPERIMENT ---")

df = pd.read_csv(input_file)

df["time"] = pd.to_datetime(df["time"])
df["target_date"] = pd.to_datetime(df["target_date"])

print("Total records:", len(df))
print("Locations:", df["location"].nunique())


# ==========================================
# 3. DEFINE FEATURES
# ==========================================

numeric_features = [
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
    "day_of_year"
]

categorical_features = ["location"]

feature_columns = numeric_features + categorical_features

target_column = "target_heavy_rainfall"


# ==========================================
# 4. CHRONOLOGICAL SPLIT
# ==========================================

# Split using target_date, not prediction date.

train_df = df[
    df["target_date"].dt.year <= 2021
].copy()

validation_df = df[
    df["target_date"].dt.year.between(2022, 2023)
].copy()

test_df = df[
    df["target_date"].dt.year.between(2024, 2025)
].copy()

print("\n--- TEMPORAL SPLIT ---")

for name, split in [
    ("Train", train_df),
    ("Validation", validation_df),
    ("Test (sealed)", test_df)
]:
    print(f"\n{name}:")
    print("Records:", len(split))
    print("Heavy-rain cases:", int(split[target_column].sum()))

print("\nTest data will NOT be evaluated.")


# ==========================================
# 5. PREPARE INPUTS
# ==========================================

X_train = train_df[feature_columns]
y_train = train_df[target_column]

X_val = validation_df[feature_columns]
y_val = validation_df[target_column]

# Numeric preprocessing
numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

# Categorical preprocessing
categorical_transformer = Pipeline(
    steps=[
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore")
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# ==========================================
# 6. DEFINE MODELS
# ==========================================

models = {
    "Dummy Classifier": DummyClassifier(
        strategy="prior"
    ),

    "Advanced Logistic Regression": Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=3000,
                    random_state=42
                )
            )
        ]
    ),

    "Advanced Random Forest": Pipeline(
        steps=[
            ("preprocessor", preprocessor),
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
        ]
    )
}


# ==========================================
# 7. TRAIN AND EVALUATE
# ==========================================

results = []

for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, 1]

    predictions = (probabilities >= 0.5).astype(int)

    ap = average_precision_score(
        y_val,
        probabilities
    )

    roc = roc_auc_score(
        y_val,
        probabilities
    )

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

    matrix = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    print("\n" + model_name)
    print("-" * 45)

    print("Average Precision:", round(ap, 6))
    print("ROC-AUC:", round(roc, 6))
    print("Precision:", round(precision, 6))
    print("Recall:", round(recall, 6))
    print("F1:", round(f1, 6))
    print("Predicted positive:", int(predictions.sum()))

    print("Confusion matrix:")
    print(matrix)

    results.append({
        "model": model_name,
        "average_precision": ap,
        "roc_auc": roc,
        "precision_at_0.5": precision,
        "recall_at_0.5": recall,
        "f1_at_0.5": f1,
        "predicted_positive": int(predictions.sum()),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn)
    })


# ==========================================
# 8. SAVE RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "average_precision",
    ascending=False
)

print("\n--- ADVANCED MODEL COMPARISON ---")

print(
    results_df.to_string(index=False)
)

results_df.to_csv(
    results_file,
    index=False
)

print("\nAdvanced ML experiment completed!")

print("Results saved at:", results_file)

print("\nIMPORTANT:")
print("Only the training and validation datasets were used.")
print("The 2024-2025 test dataset remains untouched.")
print("Threshold 0.5 is used only for diagnostic comparison.")
