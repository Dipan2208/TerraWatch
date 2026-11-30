
from datetime import date

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from backend.app.db.models import PredictionRun, RainfallPrediction


def create_prediction_run(
    db: Session,
    run_type: str,
    status: str,
    total_predictions: int,
    successful_predictions: int,
    failed_predictions: int,
    predictions: list[dict],
) -> PredictionRun:
    """Create a prediction run and save its individual results."""

    run = PredictionRun(
        run_type=run_type,
        status=status,
        total_predictions=total_predictions,
        successful_predictions=successful_predictions,
        failed_predictions=failed_predictions,
    )

    for prediction in predictions:
        run.predictions.append(
            RainfallPrediction(**prediction)
        )

    db.add(run)
    db.commit()
    db.refresh(run)

    return run


def get_prediction_run(
    db: Session,
    run_id: int,
) -> PredictionRun | None:
    """Retrieve one prediction run with its predictions."""

    statement = (
        select(PredictionRun)
        .options(selectinload(PredictionRun.predictions))
        .where(PredictionRun.id == run_id)
    )

    return db.scalar(statement)


def get_prediction_history(
    db: Session,
    limit: int = 20,
    offset: int = 0,
) -> list[PredictionRun]:
    """Retrieve prediction runs with pagination."""

    statement = (
        select(PredictionRun)
        .options(selectinload(PredictionRun.predictions))
        .order_by(PredictionRun.created_at.desc())
        .limit(limit)
        .offset(offset)
    )

    return list(db.scalars(statement).all())


def get_predictions_by_location(
    db: Session,
    location: str,
    limit: int = 20,
    offset: int = 0,
) -> list[RainfallPrediction]:
    """Retrieve prediction records for a specific location."""

    statement = (
        select(RainfallPrediction)
        .where(RainfallPrediction.location.ilike(location))
        .order_by(RainfallPrediction.issue_date.desc())
        .limit(limit)
        .offset(offset)
    )

    return list(db.scalars(statement).all())


def get_prediction_history_count(
    db: Session,
) -> int:
    """Return the total number of prediction runs."""

    from sqlalchemy import func

    statement = select(func.count(PredictionRun.id))

    return db.scalar(statement) or 0
def get_predictions_by_location_count(
    db: Session,
    location: str,
) -> int:
    """Return the total number of predictions for a location."""

    from sqlalchemy import func

    statement = (
        select(func.count(RainfallPrediction.id))
        .where(RainfallPrediction.location.ilike(location))
    )

    return db.scalar(statement) or 0