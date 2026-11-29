
import pytest
from pydantic import ValidationError

from backend.app.schemas.rainfall import RainfallFeatures


def get_valid_features():
    """Return a valid set of 17 rainfall features."""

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


def test_valid_features_are_accepted():
    result = RainfallFeatures.model_validate(
        get_valid_features()
    )

    assert len(result.model_dump()) == 17


def test_invalid_month_is_rejected():
    data = get_valid_features()
    data["month"] = 13

    with pytest.raises(ValidationError):
        RainfallFeatures.model_validate(data)


def test_invalid_day_of_year_is_rejected():
    data = get_valid_features()
    data["day_of_year"] = 400

    with pytest.raises(ValidationError):
        RainfallFeatures.model_validate(data)


def test_extra_fields_are_rejected():
    data = get_valid_features()
    data["unexpected"] = 10

    with pytest.raises(ValidationError):
        RainfallFeatures.model_validate(data)


def test_nan_rainfall_is_rejected():
    data = get_valid_features()
    data["rainfall_previous_day"] = float("nan")

    with pytest.raises(ValidationError):
        RainfallFeatures.model_validate(data)
