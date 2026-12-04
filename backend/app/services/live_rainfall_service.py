import sys
import time

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from backend.app.core.config import settings
from backend.app.core.logging_config import get_logger

logger = get_logger(__name__)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INGESTION_PATH = PROJECT_ROOT / "ml" / "src" / "ingestion"
FEATURE_PATH = PROJECT_ROOT / "ml" / "src" / "features"
MODEL_PATH = PROJECT_ROOT / "ml" / "src" / "models"

for path in [INGESTION_PATH, FEATURE_PATH, MODEL_PATH]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


# ==========================================
# 2. IMPORT EXISTING ML PIPELINE
# ==========================================

from fetch_live_weather import fetch_live_weather
from live_feature_builder import build_live_features
from predict_rainfall_risk import predict_risk

from backend.app.services.location_service import (
    get_all_locations,
)


# ==========================================
# 3. CONFIGURATION
# ==========================================

TIMEZONE = settings.TIMEZONE
PAST_DAYS = settings.LIVE_PAST_DAYS
REQUEST_DELAY_SECONDS = settings.LIVE_REQUEST_DELAY_SECONDS


# ==========================================
# 4. LIVE MULTI-LOCATION PREDICTION
# ==========================================

def generate_live_predictions():

    issue_date = datetime.now(
        ZoneInfo(TIMEZONE)
    ).date().isoformat()

    locations = get_all_locations()

    results = []

    successful = 0
    failed = 0

    for index, location in enumerate(locations, start=1):

        name = location["name"]

        logger.info(
            "Starting live rainfall prediction for %s",
            name,
        )

        try:

            # Step 1: Fetch live weather
            weather_df = fetch_live_weather(
                latitude=location["lat"],
                longitude=location["lon"],
                past_days=PAST_DAYS,
            )

            # Step 2: Generate model features
            features = build_live_features(
                weather_records=weather_df,
                issue_date=issue_date,
            )

            # Step 3: Generate prediction
            prediction = predict_risk(features)

            results.append({
                "location": name,
                "latitude": location["lat"],
                "longitude": location["lon"],
                "issue_date": issue_date,
                "complete_daily_records": len(weather_df),
                "feature_count": len(features),
                "model": prediction["model"],
                "prediction_target": prediction["prediction_target"],
                "risk_score": prediction["risk_score"],
                "risk_score_percentage": prediction[
                    "risk_score_percentage"
                ],
                "alert_decision": prediction["alert_decision"],
                "status": "SUCCESS",
                "error": None,
            })

            successful += 1

            logger.info(
                "Live prediction successful for %s | Risk: %.4f%%",
                name,
                prediction["risk_score_percentage"],
            )

        except Exception:

            results.append({
                "location": name,
                "latitude": location["lat"],
                "longitude": location["lon"],
                "issue_date": issue_date,
                "complete_daily_records": None,
                "feature_count": None,
                "model": None,
                "prediction_target": None,
                "risk_score": None,
                "risk_score_percentage": None,
                "alert_decision": None,
                "status": "FAILED",
                "error": "Live prediction failed for this location. Please try again later.",
            })

            failed += 1

            logger.exception(
                "Live prediction failed for %s",
                name,
            )

        # Avoid sending requests too rapidly.
        if index < len(locations):
            time.sleep(REQUEST_DELAY_SECONDS)

    # ==========================================
    # 5. RESPONSE SUMMARY
    # ==========================================

    return {
        "project": "TerraWatch",
        "issue_date": issue_date,
        "total_locations": len(locations),
        "successful_predictions": successful,
        "failed_predictions": failed,
        "results": results,
    }
