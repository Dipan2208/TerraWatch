
import pandas as pd
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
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

output_file = (
    project_root
    / "ml"
    / "reports"
    / "feature_ablation_results.csv"
)


# ==========================================
# 2. LOAD DATA
# ==========================================

print("\n--- TERRAWATCH FEATURE ABLATION EXPERIMENT ---")

df = pd.read_csv(input_file)

df["time"] = pd.to_datetime(df["time"])
df["target_date"] = pd.to_datetime(df["target_date"])

target = "target_heavy_rainfall"

print("Total records:", len(df))


# ==========================================
# 3. DEFINE FEATURE GROUPS
# ==========================================

original_features = [
    "rainfall_previous_day",
    "rainfall_previous_3_days",
    "rainfall_previous_7_days",
    "temperature_previous_day",
    "temperature_previous_3_day_avg",
    "humidity_previous_day",
    "wind_previous_day",
    "month",
    "day_of_year"
]

advanced_features = [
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


# ==========================================
# 4. TEMPORAL SPLIT
# ==========================================

train_df = df[
    df["target_date"].dt.year <= 2021
].copy()

validation_df = df[
    df["target_date"].dt.year.between(2022, 2023)
].copy()

print("\n--- TEMPORAL SPLIT ---")

print("Training records:", len(train_df))
print("Training positive cases:", int(train_df[target].sum()))

print("Validation records:", len(validation_df))
print("Validation positive cases:", int(validation_df[target].sum()))

print("\nTest period remains untouched.")


# ==========================================
# 5. BUILD PREPROCESSOR
# ==========================================

def build_preprocessor(numeric_features):

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore")
            )
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            (
                "cat",
                categorical_transformer,
                categorical_features
            )
        ]
    )


# ==========================================
# 6. BUILD MODELS
# ==========================================

def build_logistic(features):

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(features)),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=3000,
                    random_state=42
                )
            )
        ]
    )


def build_random_forest(features):

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(features)),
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


# ==========================================
# 7. EXPERIMENT CONFIGURATION
# ==========================================

experiments = [
    (
        "Original Features",
        "Logistic Regression",
        original_features,
        build_logistic(original_features)
    ),
    (
        "Advanced Features",
        "Logistic Regression",
        advanced_features,
        build_logistic(advanced_features)
    ),
    (
        "Original Features",
        "Random Forest",
        original_features,
        build_random_forest(original_features)
    ),
    (
        "Advanced Features",
        "Random Forest",
        advanced_features,
        build_random_forest(advanced_features)
    )
]


# ==========================================
# 8. TRAIN AND EVALUATE
# ==========================================

results = []

y_train = train_df[target]
y_val = validation_df[target]

for feature_set, model_name, features, model in experiments:

    print("\n" + "=" * 55)
    print(f"Feature set: {feature_set}")
    print(f"Model: {model_name}")
    print("Number of numeric features:", len(features))

    X_train = train_df[
        features + categorical_features
    ]

    X_val = validation_df[
        features + categorical_features
    ]

    print("\nTraining...")

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, 1]

    predictions = (
        probabilities >= 0.5
    ).astype(int)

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

    tp = int(((predictions == 1) & (y_val == 1)).sum())
    fp = int(((predictions == 1) & (y_val == 0)).sum())
    fn = int(((predictions == 0) & (y_val == 1)).sum())

    print("\nAverage Precision:", round(ap, 6))
    print("ROC-AUC:", round(roc, 6))
    print("Precision:", round(precision, 6))
    print("Recall:", round(recall, 6))
    print("F1:", round(f1, 6))
    print("True positives:", tp)
    print("False positives:", fp)
    print("False negatives:", fn)

    results.append({
        "feature_set": feature_set,
        "model": model_name,
        "numeric_feature_count": len(features),
        "average_precision": ap,
        "roc_auc": roc,
        "precision_at_0.5": precision,
        "recall_at_0.5": recall,
        "f1_at_0.5": f1,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn
    })


# ==========================================
# 9. SAVE AND DISPLAY RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "average_precision",
    ascending=False
)

print("\n--- FEATURE ABLATION COMPARISON ---")

print(
    results_df.to_string(index=False)
)

results_df.to_csv(
    output_file,
    index=False
)

print("\nFeature ablation experiment completed!")
print("Results saved at:", output_file)

print("\nTest data was not evaluated.")
