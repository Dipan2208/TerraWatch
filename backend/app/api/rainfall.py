from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.core.logging_config import get_logger

from backend.app.db.crud import (
    create_prediction_run,
    get_prediction_run,
    get_prediction_history,
    get_prediction_history_count,
    get_predictions_by_location,
    get_predictions_by_location_count,
)
from backend.app.db.session import get_db

from backend.app.schemas.rainfall import (
    RainfallFeatures,
    RainfallPredictionResponse,
    BatchRainfallPredictionResponse,
    LocationListResponse,
    LiveRainfallPredictionResponse,
    PredictionRecordResponse,
    PredictionRunResponse,
    PredictionHistoryResponse,
    LocationPredictionHistoryResponse,
)

from backend.app.services.rainfall_service import (
    generate_rainfall_prediction,
    generate_batch_predictions,
    get_model_metadata,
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
def predict_rainfall(
    features: RainfallFeatures,
    db: Session = Depends(get_db),
):

    try:
        input_features = features.model_dump()

        prediction = generate_rainfall_prediction(
            input_features
        )

        create_prediction_run(
            db=db,
            run_type="SINGLE",
            status="COMPLETED",
            total_predictions=1,
            successful_predictions=1,
            failed_predictions=0,
            predictions=[
                {
                    "record_number": 1,
                    "model": prediction["model"],
                    "prediction_target": prediction["prediction_target"],
                    "risk_score": prediction["risk_score"],
                    "risk_score_percentage": prediction["risk_score_percentage"],
                    "status": "SUCCESS",
                    "input_features": input_features,
                }
            ],
        )

        return prediction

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
    db: Session = Depends(get_db),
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
        input_records = [
            record.model_dump()
            for record in records
        ]

        predictions = generate_batch_predictions(input_records)

        if len(predictions) != len(input_records):
            raise ValueError(
                "The number of predictions does not match "
                "the number of input records."
            )

        model_metadata = get_model_metadata()

        prediction_records = []

        for prediction, features in zip(
            predictions,
            input_records,
        ):
            prediction_records.append(
                {
                    "record_number": prediction["record_number"],
                    "model": model_metadata["model_name"],
                    "prediction_target": (
                        "Next-day precipitation >= 64.5 mm"
                    ),
                    "risk_score": prediction["risk_score"],
                    "risk_score_percentage": (
                        prediction["risk_score_percentage"]
                    ),
                    "status": "SUCCESS",
                    "input_features": features,
                }
            )

        create_prediction_run(
            db=db,
            run_type="BATCH",
            status="COMPLETED",
            total_predictions=len(prediction_records),
            successful_predictions=len(prediction_records),
            failed_predictions=0,
            predictions=prediction_records,
        )

        return predictions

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
def predict_live_rainfall(
    db: Session = Depends(get_db),
):

    try:
        response = generate_live_predictions()

        results = response["results"]

        successful_predictions = sum(
            result["status"] == "SUCCESS"
            for result in results
        )

        failed_predictions = len(results) - successful_predictions

        if successful_predictions == 0:
            run_status = "FAILED"
        elif failed_predictions > 0:
            run_status = "PARTIAL"
        else:
            run_status = "COMPLETED"

        prediction_records = []

        for index, result in enumerate(results, start=1):

            prediction_records.append(
                {
                    "record_number": index,
                    "location": result["location"],
                    "latitude": result["latitude"],
                    "longitude": result["longitude"],
                    "issue_date": (
                        date.fromisoformat(result["issue_date"])
                        if result["issue_date"]
                        else None
                    ),
                    "model": result["model"],
                    "prediction_target": result["prediction_target"],
                    "risk_score": result["risk_score"],
                    "risk_score_percentage": (
                        result["risk_score_percentage"]
                    ),
                    "status": result["status"],
                    "error": result["error"],
                }
            )

        create_prediction_run(
            db=db,
            run_type="LIVE",
            status=run_status,
            total_predictions=len(results),
            successful_predictions=successful_predictions,
            failed_predictions=failed_predictions,
            predictions=prediction_records,
        )

        return response

    except Exception:
        logger.exception("Live rainfall prediction failed")

        raise HTTPException(
            status_code=500,
            detail="An internal error occurred during live rainfall prediction.",
        )
# ==========================================
# PREDICTION HISTORY ENDPOINTS
# ==========================================


@router.get(
    "/history",
    response_model=PredictionHistoryResponse,
)
def read_prediction_history(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    runs = get_prediction_history(
        db=db,
        limit=limit,
        offset=offset,
    )

    total_runs = get_prediction_history_count(db=db)

    return PredictionHistoryResponse(
        total_runs=total_runs,
        limit=limit,
        offset=offset,
        runs=runs,
    )


@router.get(
    "/history/location/{location}",
    response_model=LocationPredictionHistoryResponse,
)
def read_location_prediction_history(
    location: str,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    predictions = get_predictions_by_location(
        db=db,
        location=location,
        limit=limit,
        offset=offset,
    )

    total_records = get_predictions_by_location_count(
        db=db,
        location=location,
    )

    return LocationPredictionHistoryResponse(
        location=location,
        total_records=total_records,
        limit=limit,
        offset=offset,
        predictions=predictions,
    )


@router.get(
    "/history/{run_id}",
    response_model=PredictionRunResponse,
)
def read_prediction_run(
    run_id: int,
    db: Session = Depends(get_db),
):
    run = get_prediction_run(
        db=db,
        run_id=run_id,
    )

    if run is None:
        raise HTTPException(
            status_code=404,
            detail="Prediction run not found.",
        )

    return run