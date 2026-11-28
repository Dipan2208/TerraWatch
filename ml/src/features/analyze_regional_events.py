
import pandas as pd
from pathlib import Path

project_root = Path(__file__).resolve().parents[3]

input_file = (
    project_root / "ml" / "data" / "processed"
    / "andhra_pradesh_labeled_pilot.csv"
)

df = pd.read_csv(input_file)
df["time"] = pd.to_datetime(df["time"])

events = df[df["heavy_rainfall"] == 1].copy()

# Count how many locations experienced heavy rainfall
# on each date.
regional_events = (
    events.groupby("time")
    .agg(
        affected_locations=("location", "nunique"),
        locations=("location", lambda x: ", ".join(sorted(x))),
        maximum_rainfall=("precipitation_sum", "max")
    )
    .reset_index()
)

print("\n--- REGIONAL HEAVY RAINFALL OVERLAP ---")

print("\nDates affecting multiple locations:")

overlap = regional_events[
    regional_events["affected_locations"] > 1
]

if overlap.empty:
    print("No dates with multiple affected locations.")
else:
    print(overlap.to_string(index=False))

print("\n--- REGIONAL EVENT SUMMARY ---")

print(
    regional_events["affected_locations"]
    .value_counts()
    .sort_index()
    .rename_axis("number_of_locations")
    .to_string()
)

print("\nDates with at least one heavy-rainfall location:",
      len(regional_events))

print("\nAnalysis completed!")
