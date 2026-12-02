
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.db.session import get_db
from backend.app.db.models import PredictionRun, RainfallPrediction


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


def test_single_prediction_is_persisted_in_postgresql(
    db_session,
    monkeypatch,
):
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

    app.dependency_overrides[get_db] = lambda: db_session

    try:
        client = TestClient(app)

        response = client.post(
            "/api/v1/rainfall/predict",
            json=get_valid_record(),
        )

        assert response.status_code == 200

        data = response.json()

        assert data["risk_score"] == 0.25
        assert data["risk_score_percentage"] == 25.0

        # Verify the prediction run created by this API request.
        run = (
            db_session.query(PredictionRun)
            .filter_by(run_type="SINGLE")
            .order_by(PredictionRun.id.desc())
            .first()
        )

        assert run is not None
        assert run.status == "COMPLETED"
        assert run.total_predictions == 1
        assert run.successful_predictions == 1
        assert run.failed_predictions == 0

        # Verify the individual prediction record.
        prediction = (
            db_session.query(RainfallPrediction)
            .filter_by(run_id=run.id)
            .one()
        )

        assert prediction.record_number == 1
        assert prediction.model == "Calibrated Logistic Regression"
        assert prediction.risk_score == 0.25
        assert prediction.risk_score_percentage == 25.0
        assert prediction.status == "SUCCESS"
        assert prediction.input_features == get_valid_record()

    finally:
        app.dependency_overrides.pop(get_db, None)

def test_batch_prediction_is_persisted_in_postgresql(
    db_session,
    monkeypatch,
):
    def mock_batch_predictions(records):
        return [
            {
                "record_number": index,
                "risk_score": 0.2 + (index * 0.1),
                "risk_score_percentage": 20.0 + (index * 10.0),
                "alert_decision": None,
            }
            for index, record in enumerate(records, start=1)
        ]

    def mock_model_metadata():
        return {
            "model_name": "Calibrated Logistic Regression",
        }

    monkeypatch.setattr(
        "backend.app.api.rainfall.generate_batch_predictions",
        mock_batch_predictions,
    )

    monkeypatch.setattr(
        "backend.app.api.rainfall.get_model_metadata",
        mock_model_metadata,
    )

    app.dependency_overrides[get_db] = lambda: db_session

    try:
        client = TestClient(app)

        response = client.post(
            "/api/v1/rainfall/predict/batch",
            json=[
                get_valid_record(),
                get_valid_record(),
                get_valid_record(),
            ],
        )

        assert response.status_code == 200

        data = response.json()

        assert len(data) == 3

        run = (
            db_session.query(PredictionRun)
            .filter_by(run_type="BATCH")
            .order_by(PredictionRun.id.desc())
            .first()
        )

        assert run is not None
        assert run.status == "COMPLETED"
        assert run.total_predictions == 3
        assert run.successful_predictions == 3
        assert run.failed_predictions == 0

        predictions = (
            db_session.query(RainfallPrediction)
            .filter_by(run_id=run.id)
            .order_by(RainfallPrediction.record_number)
            .all()
        )

        assert len(predictions) == 3

        for index, prediction in enumerate(predictions, start=1):
            assert prediction.record_number == index
            assert prediction.status == "SUCCESS"
            assert prediction.model == "Calibrated Logistic Regression"
            assert prediction.input_features == get_valid_record()

    finally:
        app.dependency_overrides.pop(get_db, None)

def test_live_prediction_is_persisted_in_postgresql(
    db_session,
    monkeypatch,
):
    def mock_live_predictions():
        return {
            "project": "TerraWatch",
            "issue_date": "2026-12-02",
            "total_locations": 2,
            "successful_predictions": 2,
            "failed_predictions": 0,
            "results": [
                {
                    "location": "Amaravati",
                    "latitude": 16.5131,
                    "longitude": 80.516,
                    "issue_date": "2026-12-02",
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
                    "issue_date": "2026-12-02",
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

    app.dependency_overrides[get_db] = lambda: db_session

    try:
        client = TestClient(app)

        response = client.post(
            "/api/v1/rainfall/predict/live"
        )

        assert response.status_code == 200

        run = (
            db_session.query(PredictionRun)
            .filter_by(run_type="LIVE")
            .order_by(PredictionRun.id.desc())
            .first()
        )

        assert run is not None
        assert run.status == "COMPLETED"
        assert run.total_predictions == 2
        assert run.successful_predictions == 2
        assert run.failed_predictions == 0

        predictions = (
            db_session.query(RainfallPrediction)
            .filter_by(run_id=run.id)
            .order_by(RainfallPrediction.record_number)
            .all()
        )

        assert len(predictions) == 2

        assert predictions[0].location == "Amaravati"
        assert predictions[0].latitude == 16.5131
        assert predictions[0].longitude == 80.516
        assert predictions[0].risk_score_percentage == 20.0

        assert predictions[1].location == "Anantapur"
        assert predictions[1].risk_score_percentage == 30.0

        assert all(
            prediction.status == "SUCCESS"
            for prediction in predictions
        )

    finally:
        app.dependency_overrides.pop(get_db, None)
def test_prediction_history_reads_persisted_api_run(
    db_session,
    monkeypatch,
):
    def mock_prediction(features):
        return {
            "model": "Calibrated Logistic Regression",
            "prediction_target": "target_heavy_rainfall",
            "risk_score": 0.25,
            "risk_score_percentage": 25.0,
            "alert_decision": None,
            "message": "Test prediction",
        }

    monkeypatch.setattr(
        "backend.app.api.rainfall.generate_rainfall_prediction",
        mock_prediction,
    )

    app.dependency_overrides[get_db] = lambda: db_session

    try:
        client = TestClient(app)

        create_response = client.post(
            "/api/v1/rainfall/predict",
            json=get_valid_record(),
        )

        assert create_response.status_code == 200

        run = (
            db_session.query(PredictionRun)
            .filter_by(run_type="SINGLE")
            .order_by(PredictionRun.id.desc())
            .first()
        )

        assert run is not None

        history_response = client.get(
            "/api/v1/rainfall/history"
        )

        assert history_response.status_code == 200

        history_data = history_response.json()

        assert any(
            item["id"] == run.id
            for item in history_data["runs"]
        )

        detail_response = client.get(
            f"/api/v1/rainfall/history/{run.id}"
        )

        assert detail_response.status_code == 200

        detail_data = detail_response.json()

        assert detail_data["id"] == run.id
        assert detail_data["run_type"] == "SINGLE"
        assert detail_data["total_predictions"] == 1

    finally:
        app.dependency_overrides.pop(get_db, None)
def test_location_history_reads_persisted_live_predictions(
    db_session,
    monkeypatch,
):
    def mock_live_predictions():
        return {
            "project": "TerraWatch",
            "issue_date": "2026-12-02",
            "total_locations": 1,
            "successful_predictions": 1,
            "failed_predictions": 0,
            "results": [
                {
                    "location": "Amaravati",
                    "latitude": 16.5131,
                    "longitude": 80.516,
                    "issue_date": "2026-12-02",
                    "complete_daily_records": 32,
                    "feature_count": 17,
                    "model": "Calibrated Logistic Regression",
                    "prediction_target": "target_heavy_rainfall",
                    "risk_score": 0.2,
                    "risk_score_percentage": 20.0,
                    "alert_decision": None,
                    "status": "SUCCESS",
                    "error": None,
                }
            ],
        }

    monkeypatch.setattr(
        "backend.app.api.rainfall.generate_live_predictions",
        mock_live_predictions,
    )

    app.dependency_overrides[get_db] = lambda: db_session

    try:
        client = TestClient(app)

        create_response = client.post(
            "/api/v1/rainfall/predict/live"
        )

        assert create_response.status_code == 200

        response = client.get(
            "/api/v1/rainfall/history/location/Amaravati"
        )

        assert response.status_code == 200

        data = response.json()

        assert data["location"] == "Amaravati"
        assert data["total_records"] >= 1

        assert any(
            item["location"] == "Amaravati"
            and item["risk_score_percentage"] == 20.0
            and item["issue_date"] == "2026-12-02"
            for item in data["predictions"]
        )

    finally:
        app.dependency_overrides.pop(get_db, None)
