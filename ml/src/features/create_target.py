
import pandas as pd
from pathlib import Path

# Project directory
project_root = Path(__file__).resolve().parents[3]

# Load engineered dataset
input_file = (
    project_root / "ml" / "data" / "processed"
    / "amaravati_features.csv"
)

df = pd.read_csv(input_file)

# Official IMD heavy-rainfall threshold
HEAVY_RAIN_THRESHOLD = 64.5

# Create binary target
df["heavy_rainfall"] = (
    df["precipitation_sum"] >= HEAVY_RAIN_THRESHOLD
).astype(int)

# Target distribution
total_days = len(df)
heavy_days = int(df["heavy_rainfall"].sum())
normal_days = total_days - heavy_days

print("\n--- TERRAWATCH TARGET ANALYSIS ---")
print("Threshold:", HEAVY_RAIN_THRESHOLD, "mm")
print("Total records:", total_days)

print("\nClass distribution:")
print("Non-heavy rainfall days:", normal_days)
print("Heavy rainfall days:", heavy_days)

print("\nClass percentages:")
print("Non-heavy:", round(normal_days / total_days * 100, 2), "%")
print("Heavy:", round(heavy_days / total_days * 100, 2), "%")

# Save labelled dataset
output_file = (
    project_root / "ml" / "data" / "processed"
    / "amaravati_labeled.csv"
)

df.to_csv(output_file, index=False)

print("\nLabelled dataset saved at:")
print(output_file)
