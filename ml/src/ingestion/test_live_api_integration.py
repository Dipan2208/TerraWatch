
import sys
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import requests


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INGESTION_PATH = PROJECT_ROOT / "ml" / "src" / "ingestion"
FEATURE_PATH = PROJECT_ROOT / "ml" / "src" / "features"

sys.path.insert(0, str(INGESTION_PATH))
sys.path.insert(0, str(FEATURE_PATH))


# ==========================================
# 2. IMPORT EXISTING PIPELINE
# ==========================================

from fetch_live_weather import fetch_live_weather
from live_feature_builder import build_live_features


# ==========================================
# 3. CONFIGURATION
# ==========================================

LATITUDE = 16.5131
LONGITUDE = 80.5160

LOCATION = "Amaravati"

ISSUE_DATE = datetime.now(
    ZoneInfo("Asia/Kolkata")
).date().isoformat()

API_URL = "http://127.0.0.1:8000/api/v1/rainfall/predict"


# ==========================================
# 4. INTEGRATION TEST
# ==========================================

def main():

    print("\n==============================================")
    print("TERRAWATCH LIVE WEATHER TO FASTAPI TEST")
    print("==============================================")

    print("Location:", LOCATION)
    print("Issue date:", ISSUE_DATE)

    # Step 1: Fetch live weather
    print("\nFetching live weather...")

    weather_df = fetch_live_weather(
        latitude=LATITUDE,
        longitude=LONGITUDE,
        past_days=32,
    )

    print("Live weather ingestion: SUCCESS")
    print("Complete daily records:", len(weather_df))

    # Step 2: Generate model features
    print("\nGenerating model features...")

    features = build_live_features(
        weather_records=weather_df,
        issue_date=ISSUE_DATE,
    )

    print("Feature generation: SUCCESS")
    print("Feature count:", len(features))

    # Step 3: Send features to FastAPI
    print("\nSending features to FastAPI...")

    response = requests.post(
        API_URL,
        json=features,
        timeout=60,
    )

    print("HTTP status code:", response.status_code)

    response.raise_for_status()

    # Step 4: Read API response
    result = response.json()

    print("\n========== API PREDICTION RESULT ==========")

    for key, value in result.items():
        print(f"{key}: {value}")

    # Step 5: Basic response validation
    required_fields = [
        "model",
        "prediction_target",
        "risk_score",
        "risk_score_percentage",
        "alert_decision",
        "message",
    ]

    missing_fields = [
        field for field in required_fields
        if field not in result
    ]

    if missing_fields:
        raise ValueError(
            f"Missing API response fields: {missing_fields}"
        )

    print("\n========== TEST SUMMARY ==========")
    print("Live weather ingestion: SUCCESS")
    print("Feature generation: SUCCESS")
    print("FastAPI HTTP request: SUCCESS")
    print("Production inference through API: SUCCESS")
    print("API response validation: SUCCESS")

    print("\nTerraWatch live-to-API integration: VALIDATED")


if __name__ == "__main__":
    main()
