
from fastapi import APIRouter, HTTPException

from backend.app.core.config import settings
from backend.app.core.logging_config import get_logger
from backend.app.schemas.rainfall import (
    RainfallFeatures,
    RainfallPredictionResponse,
    BatchRainfallPredictionResponse,
    LocationListResponse,
    LiveRainfallPredictionResponse,
)

from backend.app.services.rainfall_service import (
    generate_rainfall_prediction,
    generate_batch_predictions,
)

from backend.app.services.location_service import (
    get_all_locations,
)

from backend.app.services.live_rainfall_service import (
    generate_live_predictions,
)

logger = get_logger(__name__)

router = APIRouter(
    prefix="/api/v1/rainfall",
    tags=["Rainfall Risk"],
)


@router.get(
    "/locations",
    response_model=LocationListResponse,
)
def list_locations():

    locations = get_all_locations()

    return {
        "total_locations": len(locations),
        "locations": locations,
    }


@router.post(
    "/predict",
    response_model=RainfallPredictionResponse,
)
def predict_rainfall(features: RainfallFeatures):

    try:
        return generate_rainfall_prediction(
            features.model_dump()
        )

    except Exception:
        logger.exception("Rainfall prediction failed")

        raise HTTPException(
            status_code=500,
            detail="An internal error occurred during rainfall prediction.",
        )


@router.post(
    "/predict/batch",
    response_model=list[BatchRainfallPredictionResponse],
)
def predict_rainfall_batch(
    records: list[RainfallFeatures],
):

    if not records:
        raise HTTPException(
            status_code=400,
            detail="At least one record is required.",
        )

    if len(records) > settings.MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Maximum batch size is "
                f"{settings.MAX_BATCH_SIZE} records."
            ),
        )

    try:
        return generate_batch_predictions(
            [record.model_dump() for record in records]
        )

    except Exception:
        logger.exception("Batch rainfall prediction failed")

        raise HTTPException(
            status_code=500,
            detail="An internal error occurred during batch prediction.",
        )


@router.post(
    "/predict/live",
    response_model=LiveRainfallPredictionResponse,
)
def predict_live_rainfall():

    try:
        return generate_live_predictions()

    except Exception:
        logger.exception("Live rainfall prediction failed")

        raise HTTPException(
            status_code=500,
            detail="An internal error occurred during live rainfall prediction.",
        )
