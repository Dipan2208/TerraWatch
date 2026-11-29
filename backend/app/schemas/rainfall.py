
from pydantic import BaseModel, ConfigDict, Field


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


class RainfallPredictionResponse(BaseModel):
    model: str
    prediction_target: str
    risk_score: float
    risk_score_percentage: float
    alert_decision: None = None
    message: str


class BatchRainfallPredictionResponse(BaseModel):
    record_number: int
    risk_score: float
    risk_score_percentage: float
    alert_decision: None = None
