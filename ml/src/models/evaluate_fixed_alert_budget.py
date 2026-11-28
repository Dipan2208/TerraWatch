
import math
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# 1. PROJECT CONFIGURATION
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

MODELS = {
    "Logistic Regression": "logistic_score",
    "XGBoost": "xgboost_score",
    "Monthly climatology": "month_climatology_score",
}

ALERT_BUDGETS = [0.01, 0.05, 0.10, 0.20]

# Days before the event in which an alert can count as detection.
LEAD_WINDOWS = [0, 1, 2, 3]

# ==========================================
# 2. LOAD AND VALIDATE DATA
# ==========================================

print("\n========== FIXED ALERT-BUDGET EVALUATION ==========")

df = pd.read_csv(INPUT_FILE)

df["target_date"] = pd.to_datetime(df["target_date"])
df = df.sort_values("target_date").reset_index(drop=True)

required_columns = [
    "target_date",
    "actual",
    *MODELS.values(),
]

missing = [c for c in required_columns if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

if df[required_columns].isnull().any().any():
    raise ValueError("Missing values found.")

if df["target_date"].duplicated().any():
    raise ValueError("Duplicate dates found.")

if not df["actual"].isin([0, 1]).all():
    raise ValueError("Actual labels must be binary.")

expected_dates = pd.date_range(
    df["target_date"].min(),
    df["target_date"].max(),
    freq="D"
)

if len(expected_dates) != len(df):
    raise ValueError("Date continuity check failed.")

if not (df["target_date"].reset_index(drop=True) == expected_dates).all():
    raise ValueError("Dates are not consecutive.")

print("Validation days:", len(df))
print("Positive days:", int(df["actual"].sum()))
print("Negative days:", int((df["actual"] == 0).sum()))
print("Date range:", df["target_date"].min().date(),
      "to", df["target_date"].max().date())

# ==========================================
# 3. EXTRACT ACTUAL RAINFALL EVENTS
# ==========================================

df["event_group"] = (
    df["actual"]
    .ne(df["actual"].shift())
    .cumsum()
)

events = (
    df[df["actual"] == 1]
    .groupby("event_group")
    .agg(
        event_start=("target_date", "min"),
        event_end=("target_date", "max"),
        duration_days=("actual", "size"),
    )
    .reset_index(drop=True)
)

events.insert(
    0,
    "event_id",
    [f"EVENT_{i:02d}" for i in range(1, len(events) + 1)]
)

if events.empty:
    raise ValueError("No positive rainfall events found.")

print("\nActual rainfall events:", len(events))

# ==========================================
# 4. SELECT ALERTS UNDER FIXED BUDGETS
# ==========================================

summary_records = []
event_records = []
alert_records = []

total_days = len(df)
evaluation_start = df["target_date"].min()

for model_name, score_column in MODELS.items():

    print(f"\nEvaluating: {model_name}")

    if not np.isfinite(df[score_column]).all():
        raise ValueError(
            f"Invalid scores found in {score_column}"
        )

    # Rank highest score first.
    # Date provides deterministic tie-breaking.
    ranked = df.sort_values(
        [score_column, "target_date"],
        ascending=[False, True],
        kind="mergesort"
    ).reset_index(drop=True)

    for budget in ALERT_BUDGETS:

        alert_count = math.ceil(total_days * budget)

        selected = ranked.head(alert_count).copy()

        alert_dates = set(selected["target_date"])

        cutoff_score = selected[score_column].min()

        print(
            f"  Budget {budget:.0%}: "
            f"{alert_count} alert days"
        )

        for row_number, row in enumerate(
            selected.itertuples(index=False),
            start=1
        ):
            alert_records.append({
                "model": model_name,
                "alert_budget": budget,
                "alert_rank": row_number,
                "alert_date": row.target_date,
                "score": getattr(row, score_column),
                "actual_event_day": int(row.actual),
            })

        for lead_days in LEAD_WINDOWS:

            detected_events = 0
            event_window_dates = set()

            current_event_records = []

            for _, event in events.iterrows():

                event_start = event["event_start"]
                event_end = event["event_end"]

                window_start = max(
                    evaluation_start,
                    event_start - pd.Timedelta(days=lead_days)
                )

                window_end = event_end

                window_dates = set(
                    pd.date_range(window_start, window_end, freq="D")
                )

                event_window_dates.update(window_dates)

                event_alerts = sorted(
                    alert_dates.intersection(window_dates)
                )

                detected = len(event_alerts) > 0

                if detected:
                    detected_events += 1

                    first_alert = event_alerts[0]

                    lead_before_event = max(
                        0,
                        (event_start - first_alert).days
                    )

                else:
                    first_alert = pd.NaT
                    lead_before_event = np.nan

                current_event_records.append({
                    "model": model_name,
                    "alert_budget": budget,
                    "lead_window_days": lead_days,
                    "event_id": event["event_id"],
                    "event_start": event_start,
                    "event_end": event_end,
                    "event_duration_days": event["duration_days"],
                    "detected": int(detected),
                    "first_alert_date": first_alert,
                    "lead_days_before_event": lead_before_event,
                    "alerts_in_event_window": len(event_alerts),
                })

            # Alerts within an event or its permitted lead window
            # are associated with that event.
            associated_alert_dates = (
                alert_dates.intersection(event_window_dates)
            )

            # Alerts outside all permitted event windows.
            false_alert_dates = (
                alert_dates - event_window_dates
            )

            detected_records = [
                x for x in current_event_records
                if x["detected"] == 1
            ]

            valid_leads = [
                x["lead_days_before_event"]
                for x in detected_records
                if not pd.isna(x["lead_days_before_event"])
            ]

            detected_count = detected_events
            missed_count = len(events) - detected_count

            event_detection_rate = (
                detected_count / len(events)
            )

            alert_precision = (
                len(associated_alert_dates) / alert_count
                if alert_count else np.nan
            )

            false_alert_rate = (
                len(false_alert_dates) / total_days
            )

            summary_records.append({
                "model": model_name,
                "alert_budget": budget,
                "alert_days": alert_count,
                "score_cutoff": cutoff_score,
                "lead_window_days": lead_days,
                "total_events": len(events),
                "detected_events": detected_count,
                "missed_events": missed_count,
                "event_detection_rate": event_detection_rate,
                "associated_alert_days": len(
                    associated_alert_dates
                ),
                "false_alert_days": len(false_alert_dates),
                "alert_day_precision": alert_precision,
                "false_alert_rate_per_validation_day": (
                    false_alert_rate
                ),
                "average_lead_days": (
                    np.mean(valid_leads)
                    if valid_leads else np.nan
                ),
            })

            event_records.extend(current_event_records)

# ==========================================
# 5. SAVE REPORTS
# ==========================================

summary_df = pd.DataFrame(summary_records)
event_df = pd.DataFrame(event_records)
alerts_df = pd.DataFrame(alert_records)

summary_file = (
    REPORT_DIR / "fixed_alert_budget_summary.csv"
)

event_file = (
    REPORT_DIR / "fixed_alert_budget_event_details.csv"
)

alerts_file = (
    REPORT_DIR / "fixed_alert_budget_selected_alerts.csv"
)

summary_df.to_csv(summary_file, index=False)
event_df.to_csv(event_file, index=False)
alerts_df.to_csv(alerts_file, index=False)

# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

print("\n========== FIXED ALERT-BUDGET RESULTS ==========")

display_columns = [
    "model",
    "alert_budget",
    "lead_window_days",
    "detected_events",
    "missed_events",
    "event_detection_rate",
    "false_alert_days",
    "alert_day_precision",
    "average_lead_days",
]

print(
    summary_df[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\n========== REPORTS SAVED ==========")
print(summary_file)
print(event_file)
print(alerts_file)

print("\nFixed alert-budget evaluation completed!")

