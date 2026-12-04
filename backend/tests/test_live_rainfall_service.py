
import pandas as pd

from backend.app.services import live_rainfall_service as service


def mock_prediction():
    return {
        "model": "Calibrated Logistic Regression",
        "prediction_target": "target_heavy_rainfall",
        "risk_score": 0.2,
        "risk_score_percentage": 20.0,
        "alert_decision": None,
    }


def setup_live_service(monkeypatch, locations):
    monkeypatch.setattr(
        service,
        "get_all_locations",
        lambda: locations,
    )

    monkeypatch.setattr(
        service,
        "fetch_live_weather",
        lambda **kwargs: pd.DataFrame({"rainfall": [0.0] * 32}),
    )

    monkeypatch.setattr(
        service,
        "build_live_features",
        lambda **kwargs: {"feature": 1.0},
    )

    monkeypatch.setattr(
        service,
        "predict_risk",
        lambda features: mock_prediction(),
    )

    monkeypatch.setattr(
        service.time,
        "sleep",
        lambda seconds: None,
    )


def get_test_locations():
    return [
        {"name": "Test Location A", "lat": 16.5, "lon": 80.5},
        {"name": "Test Location B", "lat": 17.5, "lon": 81.5},
        {"name": "Test Location C", "lat": 18.5, "lon": 82.5},
    ]


def test_all_locations_succeed(monkeypatch):
    locations = get_test_locations()
    setup_live_service(monkeypatch, locations)

    result = service.generate_live_predictions()

    assert result["project"] == "TerraWatch"
    assert result["total_locations"] == 3
    assert result["successful_predictions"] == 3
    assert result["failed_predictions"] == 0
    assert len(result["results"]) == 3

    for location_result in result["results"]:
        assert location_result["status"] == "SUCCESS"
        assert location_result["risk_score"] == 0.2
        assert location_result["feature_count"] == 1
        assert location_result["error"] is None


def test_one_location_failure_does_not_stop_others(monkeypatch):
    locations = get_test_locations()
    setup_live_service(monkeypatch, locations)

    def mock_weather_fetch(latitude, longitude, past_days):
        if latitude == locations[1]["lat"]:
            raise RuntimeError("Simulated weather API failure")

        return pd.DataFrame({"rainfall": [0.0] * 32})

    monkeypatch.setattr(
        service,
        "fetch_live_weather",
        mock_weather_fetch,
    )

    result = service.generate_live_predictions()

    assert result["total_locations"] == 3
    assert result["successful_predictions"] == 2
    assert result["failed_predictions"] == 1

    assert result["results"][0]["status"] == "SUCCESS"
    assert result["results"][1]["status"] == "FAILED"
    assert result["results"][2]["status"] == "SUCCESS"

    assert result["results"][1]["error"] == (
        "Live prediction failed for this location. Please try again later."
    )


def test_all_locations_fail(monkeypatch):
    locations = get_test_locations()
    setup_live_service(monkeypatch, locations)

    def mock_weather_failure(**kwargs):
        raise RuntimeError("Simulated weather service outage")

    monkeypatch.setattr(
        service,
        "fetch_live_weather",
        mock_weather_failure,
    )

    result = service.generate_live_predictions()

    assert result["total_locations"] == 3
    assert result["successful_predictions"] == 0
    assert result["failed_predictions"] == 3

    for location_result in result["results"]:
        assert location_result["status"] == "FAILED"
        assert location_result["risk_score"] is None
        assert location_result["error"] == (
            "Live prediction failed for this location. Please try again later."
        )


def test_no_locations_configured(monkeypatch):
    setup_live_service(monkeypatch, [])

    result = service.generate_live_predictions()

    assert result["total_locations"] == 0
    assert result["successful_predictions"] == 0
    assert result["failed_predictions"] == 0
    assert result["results"] == []
