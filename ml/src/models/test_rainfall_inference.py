
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "ml" / "src" / "models")
)

from predict_rainfall_risk import (
    predict_risk,
    predict_batch,
)


DATA_PATH = (
    PROJECT_ROOT
    / "ml"
    / "data"
    / "processed"
    / "andhra_pradesh_advanced_model_dataset.csv"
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


print("\n========== TERRAWATCH INFERENCE TEST ==========")

df = pd.read_csv(DATA_PATH)

sample_records = (
    df[FEATURES]
    .head(3)
    .to_dict(orient="records")
)

# Single prediction
single_result = predict_risk(sample_records[0])

print("\nSingle prediction:")
print(single_result)

# Batch predictions
batch_results = predict_batch(sample_records)

print("\nBatch predictions:")

for result in batch_results:
    print(result)

# Input validation test
print("\nTesting invalid input...")

try:
    predict_risk({"rainfall_previous_day": 10})
except ValueError as error:
    print("Invalid input correctly rejected.")
    print(error)

print("\nAll inference tests completed.")
from predict_rainfall_risk import load_model

model_a, metadata_a = load_model()
model_b, metadata_b = load_model()

assert model_a is model_b
assert metadata_a is metadata_b

print("\nModel caching: PASSED")