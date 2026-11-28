
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_FILE = (
    PROJECT_ROOT
    / "ml/reports/frozen_threshold_daily_predictions.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "ml/reports/frozen_threshold_event_evaluation.csv"
)

# Previously identified validation event clusters.
EVENTS = [
    ("EVENT_01", "2022-05-11", "2022-05-11"),
    ("EVENT_02", "2022-08-08", "2022-08-08"),
    ("EVENT_03", "2022-09-09", "2022-09-09"),
    ("EVENT_04", "2022-10-04", "2022-10-04"),
    ("EVENT_05", "2022-10-15", "2022-10-15"),
    ("EVENT_06", "2022-11-01", "2022-11-01"),
    ("EVENT_07", "2023-07-24", "2023-07-27"),
    ("EVENT_08", "2023-12-04", "2023-12-05"),
]

LEAD_WINDOW_DAYS = 3

print("\n========== FROZEN THRESHOLD EVENT AUDIT ==========")

df = pd.read_csv(INPUT_FILE)

df["target_date"] = pd.to_datetime(df["target_date"])

threshold = float(df["frozen_threshold"].iloc[0])

df["issue_date"] = (
    df["target_date"] - pd.Timedelta(days=1)
)

df["alert"] = (
    df["xgboost_daily_score"] >= threshold
).astype(int)

print(f"Frozen threshold: {threshold:.6f}")
print(f"Lead window: {LEAD_WINDOW_DAYS} days")
print(f"Validation records: {len(df)}")

results = []

for event_id, start, end in EVENTS:

    event_start = pd.Timestamp(start)
    event_end = pd.Timestamp(end)

    # Prediction target dates corresponding to:
    # 3 days before the event through the event's final day.
    window_start = (
        event_start - pd.Timedelta(days=LEAD_WINDOW_DAYS - 1)
    )

    # Include the target date after the event ends so that
    # an alert issued on the event's final day is counted.
    window_end = event_end + pd.Timedelta(days=1)

    window = df[
        (df["target_date"] >= window_start)
        & (df["target_date"] <= window_end)
    ].copy()

    alerts = window[window["alert"] == 1].copy()

    pre_event = alerts[
        alerts["issue_date"] < event_start
    ]

    ongoing_event = alerts[
        (alerts["issue_date"] >= event_start)
        & (alerts["issue_date"] <= event_end)
    ]

    detected = len(alerts) > 0

    first_alert = None
    lead_days = None

    if detected:
        first = alerts.sort_values("issue_date").iloc[0]

        first_alert = first["issue_date"]

        if first_alert < event_start:
            lead_days = (
                event_start - first_alert
            ).days

    results.append({
        "event_id": event_id,
        "event_start": event_start,
        "event_end": event_end,
        "event_duration_days": (
            event_end - event_start
        ).days + 1,
        "detected": int(detected),
        "pre_event_detected": int(len(pre_event) > 0),
        "ongoing_event_detected": int(
            len(ongoing_event) > 0
        ),
        "first_alert_issue_date": first_alert,
        "pre_event_lead_days": lead_days,
        "alerts_in_window": len(alerts),
    })

results_df = pd.DataFrame(results)

total_events = len(results_df)

detected_events = results_df["detected"].sum()

pre_event_events = results_df[
    "pre_event_detected"
].sum()

ongoing_events = results_df[
    "ongoing_event_detected"
].sum()

print("\n========== EVENT-LEVEL RESULTS ==========")

print(results_df.to_string(index=False))

print("\n========== SUMMARY ==========")

print(f"Total events: {total_events}")
print(f"Detected events: {detected_events}")
print(f"Pre-event detections: {pre_event_events}")
print(f"Ongoing-event detections: {ongoing_events}")
print(f"Missed events: {total_events - detected_events}")

print(
    "Event detection rate:",
    round(detected_events / total_events, 4)
)

pre_event_leads = results_df[
    "pre_event_lead_days"
].dropna()

if len(pre_event_leads):
    print(
        "Average pre-event lead:",
        round(pre_event_leads.mean(), 2),
        "days"
    )
else:
    print("Average pre-event lead: N/A")

# Count validation-period alerts outside all event windows.
validation = df[
    df["target_date"].between(
        "2022-01-01",
        "2023-12-31"
    )
].copy()

covered_target_dates = set()

for _, start, end in EVENTS:

    start = pd.Timestamp(start)
    end = pd.Timestamp(end)

    window_start = (
        start - pd.Timedelta(days=LEAD_WINDOW_DAYS - 1)
    )

    window_end = end + pd.Timedelta(days=1)

    covered_target_dates.update(
        pd.date_range(window_start, window_end)
    )

outside = validation[
    (~validation["target_date"].isin(covered_target_dates))
    & (validation["alert"] == 1)
]

print(
    "Total validation alert days:",
    int(validation["alert"].sum())
)

print(
    "Alerts outside evaluated event windows:",
    len(outside)
)

print(
    "Alerts inside evaluated event windows:",
    int(validation["alert"].sum()) - len(outside)
)

results_df.to_csv(OUTPUT_FILE, index=False)

print("\nSaved:", OUTPUT_FILE)
print("\nFrozen-threshold event audit completed.")
