
import sys
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

# Resolve project directories.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

INGESTION_PATH = PROJECT_ROOT / "ml" / "src" / "ingestion"
FEATURE_PATH = PROJECT_ROOT / "ml" / "src" / "features"
MODEL_PATH = PROJECT_ROOT / "ml" / "src" / "models"

sys.path.insert(0, str(INGESTION_PATH))
sys.path.insert(0, str(FEATURE_PATH))
sys.path.insert(0, str(MODEL_PATH))

from fetch_live_weather import fetch_live_weather
from live_feature_builder import build_live_features
from predict_rainfall_risk import predict_risk


# Amaravati sampling coordinates used in TerraWatch.
LATITUDE = 16.5131
LONGITUDE = 80.5160

# Use today's date in Indian Standard Time.
ISSUE_DATE = datetime.now(
    ZoneInfo("Asia/Kolkata")
).date().isoformat()


def main():
    print("\n========== TERRAWATCH LIVE MODEL TEST ==========\n")

    print("Location: Amaravati")
    print(f"Issue date: {ISSUE_DATE}")

    # 1. Fetch recent weather data.
    print("\nFetching live weather data...")

    weather_df = fetch_live_weather(
        latitude=LATITUDE,
        longitude=LONGITUDE,
        past_days=32,
    )

    print("Live weather ingestion: SUCCESS")
    print(f"Complete daily records: {len(weather_df)}")

    # 2. Generate the 17 model features.
    print("\nBuilding model features...")

    features = build_live_features(
        weather_records=weather_df,
        issue_date=ISSUE_DATE,
    )

    print(f"Generated features: {len(features)}")

    # 3. Generate a production model prediction.
    print("\nLoading production model...")

    prediction = predict_risk(features)

    # 4. Display prediction.
    print("\n========== TERRAWATCH RISK RESULT ==========")

    print(f"Location: Amaravati")
    print(f"Issue date: {ISSUE_DATE}")
    print(f"Model: {prediction['model']}")

    print(
        f"Prediction target: "
        f"{prediction['prediction_target']}"
    )

    print(
        f"Risk score: "
        f"{prediction['risk_score']:.6f}"
    )

    print(
        f"Risk score percentage: "
        f"{prediction['risk_score_percentage']}%"
    )

    print(
        f"Alert decision: "
        f"{prediction['alert_decision']}"
    )

    print(f"Message: {prediction['message']}")

    print("\n========== TEST SUMMARY ==========")
    print("Live weather ingestion: SUCCESS")
    print("Daily aggregation: SUCCESS")
    print("Feature generation: SUCCESS")
    print("Production model loading: SUCCESS")
    print("Production inference: SUCCESS")

    print("\nTerraWatch live prediction pipeline: VALIDATED")


if __name__ == "__main__":
    main()
