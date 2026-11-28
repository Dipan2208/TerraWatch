
import pandas as pd
from pathlib import Path

project_root = Path(__file__).resolve().parents[3]

file_path = (
    project_root / "ml" / "data" / "processed"
    / "amaravati_labeled.csv"
)

df = pd.read_csv(file_path)
df["time"] = pd.to_datetime(df["time"])

# Extract year
df["year"] = df["time"].dt.year

# Count heavy-rainfall events by year
yearly_events = (
    df.groupby("year")["heavy_rainfall"]
    .agg(["sum", "count"])
    .rename(columns={
        "sum": "heavy_rainfall_days",
        "count": "total_days"
    })
)

yearly_events["event_percentage"] = (
    yearly_events["heavy_rainfall_days"]
    / yearly_events["total_days"] * 100
)

print("\n--- HEAVY RAINFALL EVENTS BY YEAR ---")
print(yearly_events.round(2).to_string())

# Inspect the actual positive events
events = df[df["heavy_rainfall"] == 1].copy()

print("\n--- ALL HEAVY RAINFALL EVENTS ---")
print(
    events[
        ["time", "precipitation_sum",
         "rainfall_previous_3_days",
         "rainfall_previous_7_days"]
    ].to_string(index=False)
)

print("\n--- EVENT SUMMARY ---")
print("Total events:", len(events))
print("Maximum daily rainfall:",
      df["precipitation_sum"].max(), "mm")
print("Years containing events:",
      events["year"].nunique())
