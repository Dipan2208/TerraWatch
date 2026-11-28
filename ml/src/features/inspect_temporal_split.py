
import pandas as pd
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

project_root = Path(__file__).resolve().parents[3]

input_file = (
    project_root / "ml" / "data" / "processed"
    / "andhra_pradesh_model_dataset.csv"
)

# ==========================================
# 2. LOAD DATA
# ==========================================

df = pd.read_csv(
    input_file,
    parse_dates=["prediction_date", "target_date"]
)

print("\n--- TERRAWATCH TEMPORAL SPLIT INSPECTION ---")
print("Total records:", len(df))

# ==========================================
# 3. DEFINE CHRONOLOGICAL SPLITS
# ==========================================

train = df[df["prediction_date"].dt.year <= 2021].copy()

validation = df[
    df["prediction_date"].dt.year.isin([2022, 2023])
].copy()

test = df[
    df["prediction_date"].dt.year.isin([2024, 2025])
].copy()

splits = {
    "TRAIN": train,
    "VALIDATION": validation,
    "TEST": test
}

# ==========================================
# 4. INSPECT EACH SPLIT
# ==========================================

print("\n--- SPLIT DISTRIBUTION ---")

for name, data in splits.items():

    positive = int(data["target_heavy_rainfall"].sum())
    negative = len(data) - positive

    percentage = (
        positive / len(data) * 100
        if len(data) > 0 else 0
    )

    print(f"\n{name}")
    print("-" * 35)
    print("Records:", len(data))
    print("Start date:", data["prediction_date"].min())
    print("End date:", data["prediction_date"].max())
    print("Locations:", data["location"].nunique())
    print("Non-heavy:", negative)
    print("Heavy:", positive)
    print("Heavy percentage:", round(percentage, 3), "%")

# ==========================================
# 5. LOCATION-WISE POSITIVE COUNTS
# ==========================================

print("\n--- LOCATION-WISE POSITIVE COUNTS ---")

for name, data in splits.items():

    print(f"\n{name}")

    summary = (
        data.groupby("location")["target_heavy_rainfall"]
        .agg(["count", "sum"])
        .rename(columns={
            "count": "total_records",
            "sum": "heavy_rainfall_records"
        })
    )

    print(summary.to_string())

# ==========================================
# 6. VERIFY DATE SEPARATION
# ==========================================

print("\n--- CHRONOLOGICAL VALIDATION ---")

print(
    "Training ends before validation starts:",
    train["prediction_date"].max()
    < validation["prediction_date"].min()
)

print(
    "Validation ends before testing starts:",
    validation["prediction_date"].max()
    < test["prediction_date"].min()
)

print(
    "All three splits contain all 15 locations:",
    all(data["location"].nunique() == 15 for data in splits.values())
)

print("\nTemporal split inspection completed!")

