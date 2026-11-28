
import pandas as pd
from pathlib import Path

project_root = Path(__file__).resolve().parents[3]

input_file = (
    project_root / "ml" / "data" / "processed"
    / "andhra_pradesh_labeled_pilot.csv"
)

df = pd.read_csv(input_file)
df["time"] = pd.to_datetime(df["time"])

print("\n--- HEAVY RAINFALL EVENT ANALYSIS ---")

# 1. Heavy rainfall records
events = df[df["heavy_rainfall"] == 1].copy()

print("\nTotal heavy rainfall days:", len(events))

# 2. Rainfall intensity
print("\n--- RAINFALL INTENSITY ---")
print(
    events.groupby("location")["precipitation_sum"]
    .agg(["count", "mean", "min", "max"])
    .round(2)
)

# 3. Monthly distribution
print("\n--- HEAVY RAINFALL BY MONTH ---")
print(
    events.groupby(["location", events["time"].dt.month])
    .size()
    .unstack(fill_value=0)
)

# 4. Consecutive heavy rainfall days
print("\n--- CONSECUTIVE HEAVY RAINFALL DAYS ---")

events = events.sort_values(["location", "time"])

events["previous_event_date"] = (
    events.groupby("location")["time"].shift(1)
)

events["new_episode"] = (
    events["previous_event_date"].isna()
    | (
        (events["time"] - events["previous_event_date"])
        .dt.days > 1
    )
)

events["episode_id"] = (
    events.groupby("location")["new_episode"].cumsum()
)

episodes = (
    events.groupby(["location", "episode_id"])
    .agg(
        start_date=("time", "min"),
        end_date=("time", "max"),
        heavy_rainfall_days=("time", "count"),
        maximum_rainfall=("precipitation_sum", "max")
    )
    .reset_index()
)

print(episodes.to_string(index=False))

print("\nTotal location-specific episodes:", len(episodes))

# 5. Save episode report
output_file = (
    project_root / "ml" / "reports"
    / "heavy_rainfall_episodes.csv"
)

episodes.to_csv(output_file, index=False)

print("\nEpisode report saved at:", output_file)
