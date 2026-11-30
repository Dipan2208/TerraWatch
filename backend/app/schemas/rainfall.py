
from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


# ==========================================
# 1. RAINFALL MODEL INPUT
# ==========================================

class RainfallFeatures(BaseModel):
    """
    Input features required by the TerraWatch
    next-day heavy-rainfall prediction model.
    """

    model_config = ConfigDict(extra="forbid")

    rainfall_previous_day: float = Field(allow_inf_nan=False)
    rainfall_previous_3_days: float = Field(allow_inf_nan=False)
    rainfall_previous_7_days: float = Field(allow_inf_nan=False)
    rainfall_previous_14_days: float = Field(allow_inf_nan=False)
    rainfall_previous_30_days: float = Field(allow_inf_nan=False)

    rainfall_max_previous_7_days: float = Field(allow_inf_nan=False)
    rainy_days_previous_7_days: float = Field(allow_inf_nan=False)

    temperature_previous_day: float = Field(allow_inf_nan=False)
    temperature_previous_3_day_avg: float = Field(allow_inf_nan=False)
    temperature_change_previous_day: float = Field(allow_inf_nan=False)

    humidity_previous_day: float = Field(allow_inf_nan=False)
    humidity_previous_3_day_avg: float = Field(allow_inf_nan=False)
    humidity_change_previous_day: float = Field(allow_inf_nan=False)

    wind_previous_day: float = Field(allow_inf_nan=False)
    wind_max_previous_7_days: float = Field(allow_inf_nan=False)

    month: int = Field(ge=1, le=12)
    day_of_year: int = Field(ge=1, le=366)


# ==========================================
# 2. SINGLE PREDICTION RESPONSE
# ==========================================

class RainfallPredictionResponse(BaseModel):
    model: str
    prediction_target: str
    risk_score: float
    risk_score_percentage: float
    alert_decision: None = None
    message: str


# ==========================================
# 3. BATCH PREDICTION RESPONSE
# ==========================================

class BatchRainfallPredictionResponse(BaseModel):
    record_number: int
    risk_score: float
    risk_score_percentage: float
    alert_decision: None = None


# ==========================================
# 4. LOCATION RESPONSE
# ==========================================

class LocationResponse(BaseModel):
    name: str
    lat: float
    lon: float


class LocationListResponse(BaseModel):
    total_locations: int
    locations: list[LocationResponse]


# ==========================================
# 5. LIVE PREDICTION RESPONSE
# ==========================================

class LiveRainfallLocationResult(BaseModel):
    location: str
    latitude: float
    longitude: float
    issue_date: str
    complete_daily_records: int | None
    feature_count: int | None
    model: str | None
    prediction_target: str | None
    risk_score: float | None
    risk_score_percentage: float | None
    alert_decision: None = None
    status: str
    error: str | None


class LiveRainfallPredictionResponse(BaseModel):
    project: str
    issue_date: str
    total_locations: int
    successful_predictions: int
    failed_predictions: int
    results: list[LiveRainfallLocationResult]


# ==========================================
# 6. DATABASE PREDICTION HISTORY RESPONSES
# ==========================================

class PredictionRecordResponse(BaseModel):
    """Response schema for an individual stored prediction."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    run_id: int
    record_number: int

    location: str | None
    latitude: float | None
    longitude: float | None
    issue_date: date | None

    model: str | None
    prediction_target: str | None

    risk_score: float | None
    risk_score_percentage: float | None

    status: str
    error: str | None

    input_features: dict[str, Any] | None


class PredictionRunResponse(BaseModel):
    """Response schema for a prediction run and its records."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    run_type: str
    status: str

    total_predictions: int
    successful_predictions: int
    failed_predictions: int

    created_at: datetime

    predictions: list[PredictionRecordResponse]


class PredictionHistoryResponse(BaseModel):
    """Paginated response for prediction run history."""

    total_runs: int
    limit: int
    offset: int

    runs: list[PredictionRunResponse]


class LocationPredictionHistoryResponse(BaseModel):
    """Response schema for location-specific prediction history."""

    location: str
    total_records: int
    limit: int
    offset: int

    predictions: list[PredictionRecordResponse]