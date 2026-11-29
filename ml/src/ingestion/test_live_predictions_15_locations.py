
import sys
import time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INGESTION_PATH = PROJECT_ROOT / "ml" / "src" / "ingestion"
FEATURE_PATH = PROJECT_ROOT / "ml" / "src" / "features"
MODEL_PATH = PROJECT_ROOT / "ml" / "src" / "models"

REPORT_DIR = PROJECT_ROOT / "ml" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = REPORT_DIR / "live_predictions_15_locations.csv"

sys.path.insert(0, str(INGESTION_PATH))
sys.path.insert(0, str(FEATURE_PATH))
sys.path.insert(0, str(MODEL_PATH))


# ==========================================
# 2. IMPORT EXISTING PIPELINE
# ==========================================

from fetch_live_weather import fetch_live_weather
from live_feature_builder import build_live_features
from predict_rainfall_risk import predict_risk


# ==========================================
# 3. LOCATION CONFIGURATION
# ==========================================

locations = [
    {"name": "Amaravati", "lat": 16.5131, "lon": 80.5160},
    {"name": "Visakhapatnam", "lat": 17.6868, "lon": 83.2185},
    {"name": "Kurnool", "lat": 15.8281, "lon": 78.0373},
    {"name": "Srikakulam", "lat": 18.2969, "lon": 83.8968},
    {"name": "Vizianagaram", "lat": 18.1067, "lon": 83.3956},
    {"name": "Kakinada", "lat": 16.9891, "lon": 82.2475},
    {"name": "Rajamahendravaram", "lat": 17.0005, "lon": 81.8040},
    {"name": "Eluru", "lat": 16.7107, "lon": 81.0952},
    {"name": "Machilipatnam", "lat": 16.1875, "lon": 81.1389},
    {"name": "Guntur", "lat": 16.3067, "lon": 80.4365},
    {"name": "Ongole", "lat": 15.5057, "lon": 80.0499},
    {"name": "Nellore", "lat": 14.4426, "lon": 79.9865},
    {"name": "Tirupati", "lat": 13.6288, "lon": 79.4192},
    {"name": "Kadapa", "lat": 14.4673, "lon": 78.8242},
    {"name": "Anantapur", "lat": 14.6819, "lon": 77.6006},
]


# ==========================================
# 4. PREDICTION CONFIGURATION
# ==========================================

ISSUE_DATE = datetime.now(
    ZoneInfo("Asia/Kolkata")
).date().isoformat()

PAST_DAYS = 32


# ==========================================
# 5. LIVE PREDICTION PIPELINE
# ==========================================

def main():

    print("\n================================================")
    print("TERRAWATCH: 15-LOCATION LIVE PREDICTION TEST")
    print("================================================")

    print("Issue date:", ISSUE_DATE)
    print("Total locations:", len(locations))

    results = []

    successful = 0
    failed = 0

    for index, location in enumerate(locations, start=1):

        name = location["name"]

        print("\n------------------------------------------------")
        print(f"LOCATION {index}/{len(locations)}: {name}")
        print("------------------------------------------------")

        try:

            # Fetch live weather
            print("Fetching live weather...")

            weather_df = fetch_live_weather(
                latitude=location["lat"],
                longitude=location["lon"],
                past_days=PAST_DAYS,
            )

            print(
                "Complete daily records:",
                len(weather_df)
            )

            # Generate the 17 model features
            print("Generating model features...")

            features = build_live_features(
                weather_records=weather_df,
                issue_date=ISSUE_DATE,
            )

            print(
                "Generated features:",
                len(features)
            )

            # Generate production model prediction
            print("Running production model...")

            prediction = predict_risk(features)

            risk_score = prediction["risk_score"]
            risk_percentage = prediction["risk_score_percentage"]

            results.append({
                "location": name,
                "latitude": location["lat"],
                "longitude": location["lon"],
                "issue_date": ISSUE_DATE,
                "complete_daily_records": len(weather_df),
                "feature_count": len(features),
                "model": prediction["model"],
                "prediction_target": prediction["prediction_target"],
                "risk_score": risk_score,
                "risk_score_percentage": risk_percentage,
                "alert_decision": prediction["alert_decision"],
                "status": "SUCCESS",
                "error": None,
            })

            successful += 1

            print("\nPrediction generated successfully.")
            print(f"Risk score: {risk_score:.6f}")
            print(f"Risk score percentage: {risk_percentage}%")

        except Exception as error:

            failed += 1

            results.append({
                "location": name,
                "latitude": location["lat"],
                "longitude": location["lon"],
                "issue_date": ISSUE_DATE,
                "complete_daily_records": None,
                "feature_count": None,
                "model": None,
                "prediction_target": None,
                "risk_score": None,
                "risk_score_percentage": None,
                "alert_decision": None,
                "status": "FAILED",
                "error": str(error),
            })

            print("\nLOCATION FAILED")
            print("Error:", error)

        # Avoid sending requests too rapidly.
        if index < len(locations):
            time.sleep(1)

    # ==========================================
    # 6. SAVE RESULTS
    # ==========================================

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # ==========================================
    # 7. FINAL SUMMARY
    # ==========================================

    print("\n================================================")
    print("TERRAWATCH LIVE PREDICTION SUMMARY")
    print("================================================")

    print("Total locations:", len(locations))
    print("Successful predictions:", successful)
    print("Failed predictions:", failed)

    print("\nLocation-wise results:")

    print(
        results_df[
            [
                "location",
                "risk_score_percentage",
                "status",
            ]
        ].to_string(index=False)
    )

    print("\nReport saved at:")
    print(OUTPUT_FILE)

    print("\n================================================")

    if successful == len(locations):
        print("ALL 15 LOCATION PREDICTIONS COMPLETED SUCCESSFULLY")
    else:
        print("SOME LOCATION PREDICTIONS FAILED")

    print("================================================")


if __name__ == "__main__":
    main()
