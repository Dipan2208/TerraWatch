
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS AND SETTINGS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_FILE = (
    PROJECT_ROOT
    / "ml"
    / "reports"
    / "unseen_location_daily_predictions.csv"
)

REPORT_DIR = PROJECT_ROOT / "ml" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Descriptive threshold analysis, not final threshold selection.
THRESHOLDS = [0.001, 0.002, 0.005, 0.01, 0.02]

# How many days before an event should an alert count?
LEAD_WINDOWS = [0, 1, 2, 3]

MODELS = {
    "Logistic Regression": "logistic_score",
    "XGBoost": "xgboost_score",
    "Monthly climatology": "month_climatology_score",
}

# ==========================================
# 2. LOAD AND VALIDATE DATA
# ==========================================

print("\n========== TERRAWATCH EVENT EVALUATION ==========")

df = pd.read_csv(INPUT_FILE)

df["target_date"] = pd.to_datetime(df["target_date"])
df = df.sort_values("target_date").reset_index(drop=True)

required_columns = [
    "target_date",
    "actual",
    "logistic_score",
    "xgboost_score",
    "month_climatology_score",
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

if df["target_date"].duplicated().any():
    raise ValueError("Duplicate dates found in daily predictions.")

if df[required_columns].isnull().any().any():
    raise ValueError("Missing values found in required columns.")

if not df["actual"].isin([0, 1]).all():
    raise ValueError("Actual labels must be binary 0/1.")

expected_dates = pd.date_range(
    start=df["target_date"].min(),
    end=df["target_date"].max(),
    freq="D"
)

if len(expected_dates) != len(df):
    raise ValueError("Daily date continuity check failed.")

print("Total validation days:", len(df))
print("Positive event days:", int(df["actual"].sum()))
print("Date range:", df["target_date"].min().date(),
      "to", df["target_date"].max().date())

# ==========================================
# 3. IDENTIFY RAINFALL EVENT WINDOWS
# ==========================================

df["event_group"] = (
    df["actual"]
    .ne(df["actual"].shift())
    .cumsum()
)

positive_days = df[df["actual"] == 1].copy()

events = (
    positive_days
    .groupby("event_group")
    .agg(
        event_start=("target_date", "min"),
        event_end=("target_date", "max"),
        duration_days=("target_date", "count"),
    )
    .reset_index(drop=True)
)

events.insert(
    0,
    "event_id",
    [f"EVENT_{i:02d}" for i in range(1, len(events) + 1)]
)

print("\n========== ACTUAL RAINFALL EVENTS ==========")
print("Total events:", len(events))

print("\nEvent duration distribution:")
print(events["duration_days"].value_counts().sort_index())

print("\nEvent windows:")
print(events.to_string(index=False))

events.to_csv(
    REPORT_DIR / "rainfall_event_windows.csv",
    index=False
)

# ==========================================
# 4. EVALUATE EVENT DETECTION
# ==========================================

all_metrics = []
all_event_details = []

evaluation_start = df["target_date"].min()
evaluation_end = df["target_date"].max()

for model_name, score_column in MODELS.items():

    print(f"\nEvaluating: {model_name}")

    for threshold in THRESHOLDS:

        alerts = df.loc[
            df[score_column] >= threshold,
            "target_date"
        ]

        alert_dates = set(alerts.tolist())

        total_alert_days = len(alert_dates)

        for lead_days in LEAD_WINDOWS:

            detected_events = 0
            event_records = []

            # Union of all event detection windows.
            relevant_alert_dates = set()

            for _, event in events.iterrows():

                event_start = event["event_start"]
                event_end = event["event_end"]

                window_start = max(
                    evaluation_start,
                    event_start - pd.Timedelta(days=lead_days)
                )

                window_end = event_end

                event_window_alerts = sorted([
                    date for date in alert_dates
                    if window_start <= date <= window_end
                ])

                detected = len(event_window_alerts) > 0

                if detected:
                    detected_events += 1

                    first_alert = event_window_alerts[0]

                    lead_before_event = max(
                        0,
                        (event_start - first_alert).days
                    )

                    detection_delay = max(
                        0,
                        (first_alert - event_start).days
                    )

                    relevant_alert_dates.update(
                        event_window_alerts
                    )

                else:
                    first_alert = pd.NaT
                    lead_before_event = np.nan
                    detection_delay = np.nan

                event_records.append({
                    "model": model_name,
                    "threshold": threshold,
                    "lead_window_days": lead_days,
                    "event_id": event["event_id"],
                    "event_start": event_start,
                    "event_end": event_end,
                    "event_duration_days": event["duration_days"],
                    "detected": int(detected),
                    "first_alert_date": first_alert,
                    "lead_days_before_event": lead_before_event,
                    "detection_delay_days": detection_delay,
                    "alerts_in_event_window": len(
                        event_window_alerts
                    ),
                })

            # Alert dates outside all event detection windows.
            false_alert_dates = (
                alert_dates - relevant_alert_dates
            )

            missed_events = len(events) - detected_events

            event_detection_rate = (
                detected_events / len(events)
                if len(events) else np.nan
            )

            alert_day_precision = (
                len(relevant_alert_dates) / total_alert_days
                if total_alert_days else np.nan
            )

            false_alert_rate = (
                len(false_alert_dates) / len(df)
            )

            detected_records = [
                record for record in event_records
                if record["detected"] == 1
            ]

            valid_leads = [
                record["lead_days_before_event"]
                for record in detected_records
                if not pd.isna(record["lead_days_before_event"])
            ]

            valid_delays = [
                record["detection_delay_days"]
                for record in detected_records
                if not pd.isna(record["detection_delay_days"])
            ]

            all_metrics.append({
                "model": model_name,
                "threshold": threshold,
                "lead_window_days": lead_days,
                "total_events": len(events),
                "detected_events": detected_events,
                "missed_events": missed_events,
                "event_detection_rate": event_detection_rate,
                "total_alert_days": total_alert_days,
                "alert_days_inside_event_windows": len(
                    relevant_alert_dates
                ),
                "false_alert_days_outside_event_windows": len(
                    false_alert_dates
                ),
                "alert_day_precision": alert_day_precision,
                "false_alert_rate_per_day": false_alert_rate,
                "average_lead_days": (
                    np.mean(valid_leads) if valid_leads else np.nan
                ),
                "average_detection_delay_days": (
                    np.mean(valid_delays) if valid_delays else np.nan
                ),
            })

            all_event_details.extend(event_records)

# ==========================================
# 5. SAVE RESULTS
# ==========================================

metrics_df = pd.DataFrame(all_metrics)
details_df = pd.DataFrame(all_event_details)

metrics_file = (
    REPORT_DIR / "rainfall_event_evaluation_metrics.csv"
)

details_file = (
    REPORT_DIR / "rainfall_event_detection_details.csv"
)

metrics_df.to_csv(metrics_file, index=False)
details_df.to_csv(details_file, index=False)

# ==========================================
# 6. DISPLAY MAIN RESULTS
# ==========================================

print("\n========== EVENT EVALUATION SUMMARY ==========")

display_columns = [
    "model",
    "threshold",
    "lead_window_days",
    "detected_events",
    "missed_events",
    "event_detection_rate",
    "total_alert_days",
    "false_alert_days_outside_event_windows",
    "average_lead_days",
]

print(
    metrics_df[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\n========== REPORTS SAVED ==========")
print("Event windows:", REPORT_DIR / "rainfall_event_windows.csv")
print("Metrics:", metrics_file)
print("Event details:", details_file)

print("\nTerraWatch event evaluation completed!")
