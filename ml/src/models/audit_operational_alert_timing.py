
from pathlib import Path

import pandas as pd


# ============================================================
# TERRAWATCH: OPERATIONAL ALERT TIMING AUDIT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]
REPORTS_DIR = PROJECT_ROOT / "ml" / "reports"

ALERTS_FILE = REPORTS_DIR / "fixed_alert_budget_selected_alerts.csv"
EVENTS_FILE = REPORTS_DIR / "rainfall_event_windows.csv"

ALERT_BUDGET = 0.05
LEAD_WINDOWS = [1, 2, 3]

OUTPUT_DETAILS = REPORTS_DIR / "operational_alert_timing_event_details.csv"
OUTPUT_SUMMARY = REPORTS_DIR / "operational_alert_timing_summary.csv"
OUTPUT_ALERTS = REPORTS_DIR / "operational_alert_timing_selected_alerts.csv"


def load_data():
    alerts = pd.read_csv(ALERTS_FILE)
    events = pd.read_csv(EVENTS_FILE)

    required_alert_columns = {
        "model",
        "alert_budget",
        "alert_rank",
        "alert_date",
        "score",
    }

    required_event_columns = {
        "event_id",
        "event_start",
        "event_end",
    }

    if not required_alert_columns.issubset(alerts.columns):
        raise ValueError(
            f"Missing alert columns: "
            f"{required_alert_columns - set(alerts.columns)}"
        )

    if not required_event_columns.issubset(events.columns):
        raise ValueError(
            f"Missing event columns: "
            f"{required_event_columns - set(events.columns)}"
        )

    alerts["alert_date"] = pd.to_datetime(alerts["alert_date"])
    events["event_start"] = pd.to_datetime(events["event_start"])
    events["event_end"] = pd.to_datetime(events["event_end"])

    # Keep only the 5% alert budget.
    alerts = alerts[
        alerts["alert_budget"].round(4) == ALERT_BUDGET
    ].copy()

    # The model predicts target_date using previous-day data.
    # Therefore the alert could have been issued one day earlier.
    alerts["issue_date"] = (
        alerts["alert_date"] - pd.Timedelta(days=1)
    )

    alerts = alerts.sort_values(
        ["model", "alert_rank"]
    ).reset_index(drop=True)

    return alerts, events


def audit_model_event(model_alerts, event, lead_window):
    start = event["event_start"]
    end = event["event_end"]

    # Alerts issued strictly BEFORE the event begins.
    pre_event = model_alerts[
        (model_alerts["issue_date"] >= start - pd.Timedelta(days=lead_window))
        & (model_alerts["issue_date"] < start)
    ].copy()

    # Alerts issued while the event is already ongoing.
    ongoing = model_alerts[
        (model_alerts["issue_date"] >= start)
        & (model_alerts["issue_date"] <= end)
    ].copy()

    # Select the earliest pre-event alert, if one exists.
    if not pre_event.empty:
        first_pre_alert = pre_event.sort_values("issue_date").iloc[0]
        pre_detected = 1
        pre_alert_date = first_pre_alert["issue_date"]
        lead_days = (start - pre_alert_date).days
    else:
        pre_detected = 0
        pre_alert_date = pd.NaT
        lead_days = None

    if not ongoing.empty:
        first_ongoing_alert = ongoing.sort_values("issue_date").iloc[0]
        ongoing_detected = 1
        ongoing_alert_date = first_ongoing_alert["issue_date"]
    else:
        ongoing_detected = 0
        ongoing_alert_date = pd.NaT

    detected = int(pre_detected or ongoing_detected)

    # All alerts in the pre-event or ongoing-event window.
    event_window = model_alerts[
        (model_alerts["issue_date"] >= start - pd.Timedelta(days=lead_window))
        & (model_alerts["issue_date"] <= end)
    ]

    return {
        "model": model_alerts["model"].iloc[0],
        "alert_budget": ALERT_BUDGET,
        "lead_window_days": lead_window,
        "event_id": event["event_id"],
        "event_start": start,
        "event_end": end,
        "event_duration_days": (end - start).days + 1,
        "pre_event_detected": pre_detected,
        "first_pre_event_issue_date": pre_alert_date,
        "lead_days_before_event": lead_days,
        "ongoing_event_detected": ongoing_detected,
        "first_ongoing_issue_date": ongoing_alert_date,
        "detected": detected,
        "alerts_in_event_window": len(event_window),
    }


def main():
    print("\n========== OPERATIONAL ALERT TIMING AUDIT ==========")

    alerts, events = load_data()

    print(f"Selected alerts: {len(alerts)}")
    print(f"Actual rainfall events: {len(events)}")
    print(f"Alert budget: {ALERT_BUDGET:.0%}")

    print("\n========== ISSUE DATE VERIFICATION ==========")

    print(
        alerts[
            ["model", "alert_date", "issue_date", "score"]
        ].head(10).to_string(index=False)
    )

    all_details = []
    all_summaries = []

    for model in sorted(alerts["model"].unique()):
        model_alerts = alerts[
            alerts["model"] == model
        ].copy()

        print(f"\nEvaluating: {model}")
        print(f"Alert days: {len(model_alerts)}")

        for lead_window in LEAD_WINDOWS:
            details = []

            for _, event in events.iterrows():
                result = audit_model_event(
                    model_alerts,
                    event,
                    lead_window,
                )
                details.append(result)

            detail_df = pd.DataFrame(details)
            all_details.extend(details)

            pre_detected = int(
                detail_df["pre_event_detected"].sum()
            )

            ongoing_detected = int(
                detail_df["ongoing_event_detected"].sum()
            )

            total_detected = int(
                detail_df["detected"].sum()
            )

            missed = len(events) - total_detected

            # An event-window alert is counted once even if
            # it falls inside multiple event windows.
            in_any_event_window = pd.Series(
                False,
                index=model_alerts.index,
            )

            for _, event in events.iterrows():
                start = event["event_start"]
                end = event["event_end"]

                inside = (
                    (model_alerts["issue_date"] >=
                     start - pd.Timedelta(days=lead_window))
                    &
                    (model_alerts["issue_date"] <= end)
                )

                in_any_event_window |= inside

            useful_alerts = int(in_any_event_window.sum())
            false_alerts = len(model_alerts) - useful_alerts

            alert_precision = (
                useful_alerts / len(model_alerts)
                if len(model_alerts) else 0
            )

            valid_leads = detail_df[
                detail_df["pre_event_detected"] == 1
            ]["lead_days_before_event"].dropna()

            average_lead = (
                valid_leads.mean()
                if not valid_leads.empty
                else None
            )

            summary = {
                "model": model,
                "alert_budget": ALERT_BUDGET,
                "lead_window_days": lead_window,
                "total_alert_days": len(model_alerts),
                "total_events": len(events),
                "pre_event_detected": pre_detected,
                "ongoing_event_detected": ongoing_detected,
                "total_detected_events": total_detected,
                "missed_events": missed,
                "event_detection_rate": total_detected / len(events),
                "false_alert_days": false_alerts,
                "alerts_in_event_windows": useful_alerts,
                "event_window_alert_precision": alert_precision,
                "average_pre_event_lead_days": average_lead,
            }

            all_summaries.append(summary)

            print(
                f"  {lead_window}-day window | "
                f"Pre-event: {pre_detected}/{len(events)} | "
                f"Ongoing: {ongoing_detected}/{len(events)} | "
                f"Any detection: {total_detected}/{len(events)} | "
                f"False alert days: {false_alerts}"
            )

    details_df = pd.DataFrame(all_details)
    summary_df = pd.DataFrame(all_summaries)

    details_df.to_csv(OUTPUT_DETAILS, index=False)
    summary_df.to_csv(OUTPUT_SUMMARY, index=False)

    # Save the selected alerts with their operational issue dates.
    alerts.to_csv(OUTPUT_ALERTS, index=False)

    print("\n========== FINAL SUMMARY ==========")

    print(
        summary_df[
            [
                "model",
                "lead_window_days",
                "pre_event_detected",
                "ongoing_event_detected",
                "total_detected_events",
                "missed_events",
                "false_alert_days",
                "average_pre_event_lead_days",
            ]
        ].to_string(index=False)
    )

    print("\n========== REPORTS SAVED ==========")
    print(OUTPUT_DETAILS)
    print(OUTPUT_SUMMARY)
    print(OUTPUT_ALERTS)

    print("\nOperational timing audit completed!")


if __name__ == "__main__":
    main()
