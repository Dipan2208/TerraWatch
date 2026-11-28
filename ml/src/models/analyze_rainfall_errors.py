
import pandas as pd
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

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


# ==========================================
# 2. LOAD DATA
# ==========================================

print("\n--- TERRAWATCH MODEL ERROR ANALYSIS ---")

df = pd.read_csv(input_file)

df["time"] = pd.to_datetime(df["time"])
df["target_date"] = pd.to_datetime(df["target_date"])

target = "target_heavy_rainfall"

# ==========================================
# 3. DEFINE ORIGINAL FEATURES
# ==========================================

numeric_features = [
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

categorical_features = ["location"]

feature_columns = numeric_features + categorical_features


# ==========================================
# 4. TEMPORAL SPLIT
# ==========================================

train_df = df[
    df["target_date"].dt.year <= 2021
].copy()

validation_df = df[
    df["target_date"].dt.year.between(2022, 2023)
].copy()

print("Training records:", len(train_df))
print("Validation records:", len(validation_df))
print("Validation heavy-rain cases:", int(validation_df[target].sum()))


# ==========================================
# 5. BUILD LOGISTIC REGRESSION
# ==========================================

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

model = Pipeline(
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
)


# ==========================================
# 6. TRAIN AND PREDICT
# ==========================================

X_train = train_df[feature_columns]
y_train = train_df[target]

X_val = validation_df[feature_columns]
y_val = validation_df[target]

print("\nTraining original Logistic Regression...")

model.fit(X_train, y_train)

probabilities = model.predict_proba(X_val)[:, 1]

threshold = 0.5

predictions = (probabilities >= threshold).astype(int)

results = validation_df[
    ["time", "target_date", "location", target]
].copy()

results["predicted_probability"] = probabilities
results["predicted_class"] = predictions

results["result"] = "True Negative"

results.loc[
    (results[target] == 1) & (results["predicted_class"] == 1),
    "result"
] = "True Positive"

results.loc[
    (results[target] == 0) & (results["predicted_class"] == 1),
    "result"
] = "False Positive"

results.loc[
    (results[target] == 1) & (results["predicted_class"] == 0),
    "result"
] = "False Negative"

print(
    "\nValidation Average Precision:",
    round(average_precision_score(y_val, probabilities), 6)
)

print("\nOverall prediction breakdown:")
print(results["result"].value_counts())


# ==========================================
# 7. LOCATION-WISE ERROR ANALYSIS
# ==========================================

location_summary = (
    results.groupby("location")
    .agg(
        actual_heavy_days=(target, "sum"),
        predicted_heavy_days=("predicted_class", "sum"),
        true_positives=(
            "result",
            lambda x: (x == "True Positive").sum()
        ),
        false_positives=(
            "result",
            lambda x: (x == "False Positive").sum()
        ),
        false_negatives=(
            "result",
            lambda x: (x == "False Negative").sum()
        )
    )
    .reset_index()
)

location_summary["precision"] = (
    location_summary["true_positives"]
    / location_summary["predicted_heavy_days"].replace(0, float("nan"))
)

location_summary["recall"] = (
    location_summary["true_positives"]
    / location_summary["actual_heavy_days"].replace(0, float("nan"))
)

location_summary = location_summary.sort_values(
    "false_positives",
    ascending=False
)

location_summary.to_csv(
    report_dir / "location_error_analysis.csv",
    index=False
)

print("\n--- LOCATION-WISE ERROR ANALYSIS ---")
print(location_summary.to_string(index=False))


# ==========================================
# 8. MONTH-WISE ERROR ANALYSIS
# ==========================================

results["target_month"] = results["target_date"].dt.month

month_summary = (
    results.groupby("target_month")
    .agg(
        actual_heavy_days=(target, "sum"),
        predicted_heavy_days=("predicted_class", "sum"),
        true_positives=(
            "result",
            lambda x: (x == "True Positive").sum()
        ),
        false_positives=(
            "result",
            lambda x: (x == "False Positive").sum()
        ),
        false_negatives=(
            "result",
            lambda x: (x == "False Negative").sum()
        )
    )
    .reset_index()
)

month_summary.to_csv(
    report_dir / "monthly_error_analysis.csv",
    index=False
)

print("\n--- MONTH-WISE ERROR ANALYSIS ---")
print(month_summary.to_string(index=False))


# ==========================================
# 9. FALSE POSITIVE INVESTIGATION
# ==========================================

false_positives = results[
    results["result"] == "False Positive"
].copy()

false_positives = false_positives.sort_values(
    "predicted_probability",
    ascending=False
)

false_positives.to_csv(
    report_dir / "false_positive_cases.csv",
    index=False
)

print("\n--- TOP 10 FALSE POSITIVE CASES ---")

print(
    false_positives[
        [
            "location",
            "target_date",
            "predicted_probability"
        ]
    ].head(10).to_string(index=False)
)


# ==========================================
# 10. FALSE NEGATIVE INVESTIGATION
# ==========================================

false_negatives = results[
    results["result"] == "False Negative"
].copy()

false_negatives = false_negatives.sort_values(
    "predicted_probability",
    ascending=False
)

false_negatives.to_csv(
    report_dir / "false_negative_cases.csv",
    index=False
)

print("\n--- MISSED HEAVY-RAINFALL CASES ---")

if len(false_negatives) > 0:
    print(
        false_negatives[
            [
                "location",
                "target_date",
                "predicted_probability"
            ]
        ].to_string(index=False)
    )
else:
    print("No missed cases.")


# ==========================================
# 11. SAVE COMPLETE PREDICTIONS
# ==========================================

results.to_csv(
    report_dir / "validation_predictions.csv",
    index=False
)

print("\nError analysis completed!")

print("Reports saved in:", report_dir)

print("\nThe 2024-2025 test dataset remains untouched.")
