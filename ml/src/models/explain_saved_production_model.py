
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

MODEL_FILE = ROOT / "ml" / "models" / "terrawatch_rainfall_risk.joblib"
PREDICTIONS_FILE = (
    ROOT / "ml" / "reports" / "saved_production_point_predictions.csv"
)
REPORTS_DIR = ROOT / "ml" / "reports"

OUTPUTS = {
    "coefficients": REPORTS_DIR / "saved_production_explainability_coefficients.csv",
    "global": REPORTS_DIR / "saved_production_explainability_global.csv",
    "local": REPORTS_DIR / "saved_production_explainability_local.csv",
    "contributions": REPORTS_DIR / "saved_production_explainability_contributions.csv",
}

# Never overwrite an existing report.
for path in OUTPUTS.values():
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing report: {path}"
        )

FEATURES = [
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

print("\nSAVED PRODUCTION MODEL EXPLAINABILITY")
print("=" * 65)

# ============================================================
# 2. LOAD MODEL AND EVALUATION DATA
# ============================================================

model = joblib.load(MODEL_FILE)

df = pd.read_csv(
    PREDICTIONS_FILE,
    parse_dates=["time", "target_date"],
)

required = [
    "time",
    "target_date",
    "location",
    "target_heavy_rainfall",
    "predicted_risk",
] + FEATURES

missing = [column for column in required if column not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

if df.empty:
    raise ValueError("Prediction dataset is empty.")

if df[FEATURES].isna().any().any():
    raise ValueError("Unexpected missing feature values.")

X = df[FEATURES].copy()

if not np.isfinite(X.to_numpy(dtype=float)).all():
    raise ValueError("Non-finite feature values found.")

print("Prediction records:", len(df))
print("Feature count:", len(FEATURES))
print("Model type:", type(model).__name__)

# ============================================================
# 3. EXTRACT FROZEN LOGISTIC REGRESSION PIPELINE
# ============================================================

calibrated = model.calibrated_classifiers_[0]
pipeline = calibrated.estimator

imputer = pipeline.named_steps["imputer"]
scaler = pipeline.named_steps["scaler"]
classifier = pipeline.named_steps["classifier"]

model_features = list(pipeline.feature_names_in_)

if model_features != FEATURES:
    raise ValueError(
        "Feature order does not match the saved model."
    )

if classifier.classes_.tolist() != [0, 1]:
    raise ValueError(
        f"Unexpected classifier classes: {classifier.classes_}"
    )

coefficients = classifier.coef_[0]
intercept = float(classifier.intercept_[0])

# ============================================================
# 4. RECONSTRUCT LOGISTIC REGRESSION CONTRIBUTIONS
# ============================================================

X_imputed = imputer.transform(X)
X_scaled = scaler.transform(X_imputed)

decision_scores = classifier.decision_function(X_scaled)

contributions = X_scaled * coefficients

reconstructed_scores = (
    contributions.sum(axis=1) + intercept
)

max_score_error = float(
    np.max(np.abs(decision_scores - reconstructed_scores))
)

if max_score_error > 1e-8:
    raise ValueError(
        "Feature contributions do not reconstruct the model score."
    )

print("\nLOGISTIC REGRESSION RECONSTRUCTION")
print("Maximum score reconstruction error:", max_score_error)
print("Reconstruction: PASSED")

# ============================================================
# 5. VERIFY CALIBRATED PREDICTIONS
# ============================================================

calibrated_probabilities = model.predict_proba(X)[:, 1]

stored_probabilities = df["predicted_risk"].to_numpy(dtype=float)

max_probability_error = float(
    np.max(
        np.abs(
            calibrated_probabilities - stored_probabilities
        )
    )
)

print("\nCALIBRATED PROBABILITY VERIFICATION")
print("Maximum probability difference:", max_probability_error)

if max_probability_error > 1e-7:
    raise ValueError(
        "Saved model probabilities do not match stored predictions."
    )

print("Probability verification: PASSED")

# ============================================================
# 6. GLOBAL COEFFICIENT REPORT
# ============================================================

coefficient_report = pd.DataFrame(
    {
        "feature": FEATURES,
        "standardized_coefficient": coefficients,
        "absolute_coefficient": np.abs(coefficients),
        "direction": np.where(
            coefficients > 0,
            "Positive",
            np.where(coefficients < 0, "Negative", "Zero"),
        ),
    }
).sort_values(
    "absolute_coefficient",
    ascending=False,
)

coefficient_report.to_csv(
    OUTPUTS["coefficients"],
    index=False,
)

# ============================================================
# 7. GLOBAL CONTRIBUTION REPORT
# ============================================================

global_report = pd.DataFrame(
    {
        "feature": FEATURES,
        "standardized_coefficient": coefficients,
        "mean_absolute_contribution": np.mean(
            np.abs(contributions),
            axis=0,
        ),
        "mean_signed_contribution": np.mean(
            contributions,
            axis=0,
        ),
        "median_absolute_contribution": np.median(
            np.abs(contributions),
            axis=0,
        ),
    }
).sort_values(
    "mean_absolute_contribution",
    ascending=False,
)

global_report.to_csv(
    OUTPUTS["global"],
    index=False,
)

# ============================================================
# 8. LOCAL EXPLANATIONS FOR EVERY PREDICTION
# ============================================================

positive_indices = np.argmax(contributions, axis=1)
negative_indices = np.argmin(contributions, axis=1)

local_report = df[
    [
        "time",
        "target_date",
        "location",
        "target_heavy_rainfall",
        "predicted_risk",
    ]
].copy()

local_report["risk_rank"] = (
    local_report["predicted_risk"]
    .rank(method="first", ascending=False)
    .astype(int)
)

local_report["logistic_intercept"] = intercept
local_report["logistic_decision_score"] = decision_scores
local_report["reconstructed_decision_score"] = reconstructed_scores

local_report["largest_positive_feature"] = [
    FEATURES[index] for index in positive_indices
]

local_report["largest_positive_contribution"] = (
    contributions[
        np.arange(len(df)),
        positive_indices,
    ]
)

local_report["largest_negative_feature"] = [
    FEATURES[index] for index in negative_indices
]

local_report["largest_negative_contribution"] = (
    contributions[
        np.arange(len(df)),
        negative_indices,
    ]
)

local_report = local_report.sort_values(
    "predicted_risk",
    ascending=False,
)

local_report.to_csv(
    OUTPUTS["local"],
    index=False,
)

# ============================================================
# 9. FULL FEATURE CONTRIBUTION REPORT
# ============================================================

long_report = pd.DataFrame(
    {
        "time": np.repeat(df["time"].to_numpy(), len(FEATURES)),
        "target_date": np.repeat(
            df["target_date"].to_numpy(),
            len(FEATURES),
        ),
        "location": np.repeat(
            df["location"].to_numpy(),
            len(FEATURES),
        ),
        "target_heavy_rainfall": np.repeat(
            df["target_heavy_rainfall"].to_numpy(),
            len(FEATURES),
        ),
        "predicted_risk": np.repeat(
            stored_probabilities,
            len(FEATURES),
        ),
        "feature": np.tile(FEATURES, len(df)),
        "raw_feature_value": X.to_numpy().ravel(),
        "imputed_feature_value": X_imputed.ravel(),
        "standardized_feature_value": X_scaled.ravel(),
        "standardized_coefficient": np.tile(
            coefficients,
            len(df),
        ),
        "contribution_to_logistic_score": contributions.ravel(),
    }
)

long_report.to_csv(
    OUTPUTS["contributions"],
    index=False,
)

# ============================================================
# 10. SUMMARY
# ============================================================

print("\nTOP FEATURES BY ABSOLUTE COEFFICIENT")
print(coefficient_report.head(10).to_string(index=False))

print("\nTOP FEATURES BY MEAN ABSOLUTE CONTRIBUTION")
print(global_report.head(10).to_string(index=False))

print("\nMODEL DETAILS")
print("Calibration method:", calibrated.method)
print("Sigmoid A:", calibrated.calibrators[0].a_)
print("Sigmoid B:", calibrated.calibrators[0].b_)
print("Logistic intercept:", intercept)

print("\nREPORTS CREATED")
for path in OUTPUTS.values():
    print(path)

print("\nEXPLAINABILITY COMPLETED")
print("No retraining or model modification performed.")

print("\nINTERPRETATION LIMITATIONS")
print(
    "Contributions explain the Logistic Regression decision score, "
    "not additive changes in calibrated probability."
)
print(
    "Correlated features can share or offset contributions. "
    "Coefficients and contributions are not causal effects."
)
