
import pandas as pd
from pathlib import Path

# 1. Project paths
project_root = Path(__file__).resolve().parents[3]

input_file = (
    project_root / "ml" / "data" / "processed"
    / "andhra_pradesh_labeled_15_locations.csv"
)

output_file = (
    project_root / "ml" / "reports"
    / "heavy_rainfall_episodes.csv"
)

# 2. Load labelled data
df = pd.read_csv(input_file, parse_dates=["time"])

# 3. Keep only heavy rainfall records
heavy = df[df["heavy_rainfall"] == 1].copy()

heavy = heavy.sort_values(["location", "time"])

print("\n--- TERRAWATCH RAINFALL EPISODE AUDIT ---")
print("Heavy rainfall records:", len(heavy))

# 4. Identify separate episodes within each location
# Consecutive heavy-rainfall dates belong to the same episode.
heavy["date_gap"] = (
    heavy.groupby("location")["time"]
    .diff()
    .dt.days
)

heavy["new_episode"] = (
    heavy["date_gap"].isna()
    | (heavy["date_gap"] > 1)
)

heavy["episode_number"] = (
    heavy.groupby("location")["new_episode"]
    .cumsum()
)

# 5. Summarise each episode
episodes = (
    heavy.groupby(["location", "episode_number"])
    .agg(
        start_date=("time", "min"),
        end_date=("time", "max"),
        duration_days=("time", "count"),
        maximum_rainfall_mm=("precipitation_sum", "max"),
        total_rainfall_mm=("precipitation_sum", "sum")
    )
    .reset_index()
)

# 6. Overall summary
print("\n--- EPISODE SUMMARY ---")
print("Total heavy-rainfall records:", len(heavy))
print("Total local rainfall episodes:", len(episodes))

print("\nEpisode duration distribution:")
print(episodes["duration_days"].value_counts().sort_index())

print("\n--- LOCATION-WISE EPISODES ---")
print(
    episodes.groupby("location")
    .size()
    .sort_values(ascending=False)
)

# 7. Display longest episodes
print("\n--- LONGEST RAINFALL EPISODES ---")
print(
    episodes.sort_values(
        ["duration_days", "maximum_rainfall_mm"],
        ascending=False
    ).head(20).to_string(index=False)
)

# 8. Save episode report
output_file.parent.mkdir(parents=True, exist_ok=True)
episodes.to_csv(output_file, index=False)

print("\nEpisode audit completed!")
print("Saved at:", output_file)
