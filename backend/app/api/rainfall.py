
from fastapi import APIRouter, HTTPException

from backend.app.schemas.rainfall import (
    RainfallFeatures,
    RainfallPredictionResponse,
    BatchRainfallPredictionResponse,
)

from backend.app.services.rainfall_service import (
    generate_rainfall_prediction,
    generate_batch_predictions,
)


router = APIRouter(
    prefix="/api/v1/rainfall",
    tags=["Rainfall Risk"],
)


@router.post(
    "/predict",
    response_model=RainfallPredictionResponse,
)
def predict_rainfall(features: RainfallFeatures):

    try:
        return generate_rainfall_prediction(
            features.model_dump()
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}",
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

    if len(records) > 100:
        raise HTTPException(
            status_code=400,
            detail="Maximum batch size is 100 records.",
        )

    try:
        return generate_batch_predictions(
            [record.model_dump() for record in records]
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Batch prediction failed: {str(error)}",
        )
