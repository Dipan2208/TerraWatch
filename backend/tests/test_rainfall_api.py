from datetime import date, datetime, timezone
from types import SimpleNamespace

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.core.config import settings


client = TestClient(app)


def get_valid_record():
    return {
        "rainfall_previous_day": 0.0,
        "rainfall_previous_3_days": 0.0,
        "rainfall_previous_7_days": 0.0,
        "rainfall_previous_14_days": 0.0,
        "rainfall_previous_30_days": 0.0,
        "rainfall_max_previous_7_days": 0.0,
        "rainy_days_previous_7_days": 0.0,
        "temperature_previous_day": 25.0,
        "temperature_previous_3_day_avg": 25.0,
        "temperature_change_previous_day": 0.0,
        "humidity_previous_day": 70.0,
        "humidity_previous_3_day_avg": 70.0,
        "humidity_change_previous_day": 0.0,
        "wind_previous_day": 10.0,
        "wind_max_previous_7_days": 15.0,
        "month": 11,
        "day_of_year": 333,
    }


def test_empty_batch_is_rejected():
    response = client.post(
        "/api/v1/rainfall/predict/batch",
        json=[],
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "At least one record is required."


def test_oversized_batch_is_rejected():
    records = [
        get_valid_record()
        for _ in range(settings.MAX_BATCH_SIZE + 1)
    ]

    response = client.post(
        "/api/v1/rainfall/predict/batch",
        json=records,
    )

    assert response.status_code == 400
    assert "Maximum batch size" in response.json()["detail"]


def test_invalid_batch_record_is_rejected():
    record = get_valid_record()
    record["month"] = 13

    response = client.post(
        "/api/v1/rainfall/predict/batch",
        json=[record],
    )

    assert response.status_code == 422


def test_valid_batch_prediction(monkeypatch):
    def mock_batch_predictions(records):
        return [
            {
                "record_number": index,
                "risk_score": 0.2,
                "risk_score_percentage": 20.0,
                "alert_decision": None,
            }
            for index, record in enumerate(records, start=1)
        ]

    monkeypatch.setattr(
        "backend.app.api.rainfall.generate_batch_predictions",
        mock_batch_predictions,
    )

    response = client.post(
        "/api/v1/rainfall/predict/batch",
        json=[get_valid_record(), get_valid_record()],
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data) == 2
    assert data[0]["record_number"] == 1
    assert data[1]["record_number"] == 2
    assert data[0]["risk_score"] == 0.2
    assert data[0]["risk_score_percentage"] == 20.0
    assert data[0]["alert_decision"] is None

def test_valid_single_prediction(monkeypatch):
    def mock_prediction(features):
        return {
            "model": "Calibrated Logistic Regression",
            "prediction_target": "target_heavy_rainfall",
            "risk_score": 0.25,
            "risk_score_percentage": 25.0,
            "alert_decision": None,
            "message": "Rainfall risk prediction generated.",
        }

    monkeypatch.setattr(
        "backend.app.api.rainfall.generate_rainfall_prediction",
        mock_prediction,
    )

    response = client.post(
        "/api/v1/rainfall/predict",
        json=get_valid_record(),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["model"] == "Calibrated Logistic Regression"
    assert data["prediction_target"] == "target_heavy_rainfall"
    assert data["risk_score"] == 0.25
    assert data["risk_score_percentage"] == 25.0
    assert data["alert_decision"] is None


def test_invalid_single_prediction_is_rejected():
    record = get_valid_record()
    record["month"] = 13

    response = client.post(
        "/api/v1/rainfall/predict",
        json=record,
    )

    assert response.status_code == 422


def test_single_prediction_service_failure(monkeypatch):
    def mock_prediction_failure(features):
        raise RuntimeError("Simulated model failure")

    monkeypatch.setattr(
        "backend.app.api.rainfall.generate_rainfall_prediction",
        mock_prediction_failure,
    )

    response = client.post(
        "/api/v1/rainfall/predict",
        json=get_valid_record(),
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "An internal error occurred during rainfall prediction."
    )

def test_live_prediction_success(monkeypatch):
    def mock_live_predictions():
        return {
            "project": "TerraWatch",
            "issue_date": "2026-11-29",
            "total_locations": 2,
            "successful_predictions": 2,
            "failed_predictions": 0,
            "results": [
                {
                    "location": "Amaravati",
                    "latitude": 16.5131,
                    "longitude": 80.516,
                    "issue_date": "2026-11-29",
                    "complete_daily_records": 32,
                    "feature_count": 17,
                    "model": "Calibrated Logistic Regression",
                    "prediction_target": "target_heavy_rainfall",
                    "risk_score": 0.2,
                    "risk_score_percentage": 20.0,
                    "alert_decision": None,
                    "status": "SUCCESS",
                    "error": None,
                },
                {
                    "location": "Anantapur",
                    "latitude": 14.6819,
                    "longitude": 77.6006,
                    "issue_date": "2026-11-29",
                    "complete_daily_records": 32,
                    "feature_count": 17,
                    "model": "Calibrated Logistic Regression",
                    "prediction_target": "target_heavy_rainfall",
                    "risk_score": 0.3,
                    "risk_score_percentage": 30.0,
                    "alert_decision": None,
                    "status": "SUCCESS",
                    "error": None,
                },
            ],
        }

    monkeypatch.setattr(
        "backend.app.api.rainfall.generate_live_predictions",
        mock_live_predictions,
    )

    response = client.post("/api/v1/rainfall/predict/live")

    assert response.status_code == 200

    data = response.json()

    assert data["project"] == "TerraWatch"
    assert data["total_locations"] == 2
    assert data["successful_predictions"] == 2
    assert data["failed_predictions"] == 0
    assert len(data["results"]) == 2
    assert data["results"][0]["location"] == "Amaravati"
    assert data["results"][0]["status"] == "SUCCESS"


def test_live_prediction_service_failure(monkeypatch):
    def mock_live_failure():
        raise RuntimeError("Simulated live service failure")

    monkeypatch.setattr(
        "backend.app.api.rainfall.generate_live_predictions",
        mock_live_failure,
    )

    response = client.post("/api/v1/rainfall/predict/live")

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "An internal error occurred during live rainfall prediction."
    )
def get_mock_prediction_record():
    return SimpleNamespace(
        id=1,
        run_id=10,
        record_number=1,
        location="Amaravati",
        latitude=16.5131,
        longitude=80.516,
        issue_date=date(2026, 12, 1),
        model="Calibrated Logistic Regression",
        prediction_target="Next-day precipitation >= 64.5 mm",
        risk_score=0.2,
        risk_score_percentage=20.0,
        status="SUCCESS",
        error=None,
        input_features=None,
    )


def get_mock_prediction_run():
    return SimpleNamespace(
        id=10,
        run_type="LIVE",
        status="COMPLETED",
        total_predictions=1,
        successful_predictions=1,
        failed_predictions=0,
        created_at=datetime(
            2026, 12, 1, 10, 0, tzinfo=timezone.utc
        ),
        predictions=[get_mock_prediction_record()],
    )
def test_prediction_history_success(monkeypatch):
    mock_run = get_mock_prediction_run()

    monkeypatch.setattr(
        "backend.app.api.rainfall.get_prediction_history",
        lambda db, limit, offset: [mock_run],
    )

    monkeypatch.setattr(
        "backend.app.api.rainfall.get_prediction_history_count",
        lambda db: 1,
    )

    response = client.get(
        "/api/v1/rainfall/history?limit=20&offset=0"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total_runs"] == 1
    assert data["limit"] == 20
    assert data["offset"] == 0
    assert len(data["runs"]) == 1
    assert data["runs"][0]["id"] == 10
    assert data["runs"][0]["run_type"] == "LIVE"
    assert data["runs"][0]["predictions"][0]["location"] == "Amaravati"


def test_location_prediction_history_success(monkeypatch):
    mock_record = get_mock_prediction_record()

    monkeypatch.setattr(
        "backend.app.api.rainfall.get_predictions_by_location",
        lambda db, location, limit, offset: [mock_record],
    )

    monkeypatch.setattr(
        "backend.app.api.rainfall.get_predictions_by_location_count",
        lambda db, location: 1,
    )

    response = client.get(
        "/api/v1/rainfall/history/location/Amaravati"
        "?limit=20&offset=0"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["location"] == "Amaravati"
    assert data["total_records"] == 1
    assert data["limit"] == 20
    assert data["offset"] == 0
    assert len(data["predictions"]) == 1
    assert data["predictions"][0]["run_id"] == 10


def test_prediction_run_history_success(monkeypatch):
    mock_run = get_mock_prediction_run()

    monkeypatch.setattr(
        "backend.app.api.rainfall.get_prediction_run",
        lambda db, run_id: mock_run if run_id == 10 else None,
    )

    response = client.get("/api/v1/rainfall/history/10")

    assert response.status_code == 200

    data = response.json()

    assert data["id"] == 10
    assert data["run_type"] == "LIVE"
    assert data["status"] == "COMPLETED"
    assert len(data["predictions"]) == 1


def test_prediction_run_history_not_found(monkeypatch):
    monkeypatch.setattr(
        "backend.app.api.rainfall.get_prediction_run",
        lambda db, run_id: None,
    )

    response = client.get("/api/v1/rainfall/history/999999")

    assert response.status_code == 404
    assert response.json()["detail"] == "Prediction run not found."