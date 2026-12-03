
from datetime import date

import pytest
from sqlalchemy.exc import IntegrityError

from backend.app.db.crud import (
    create_prediction_run,
    get_prediction_run,
    get_prediction_history,
    get_prediction_history_count,
    get_predictions_by_location,
    get_predictions_by_location_count,
)
from backend.app.db.models import PredictionRun, RainfallPrediction


def get_valid_prediction(record_number=1, location="Amaravati"):
    return {
        "record_number": record_number,
        "location": location,
        "latitude": 16.5131,
        "longitude": 80.516,
        "issue_date": date(2026, 12, 2),
        "model": "Calibrated Logistic Regression",
        "prediction_target": "Next-day heavy rainfall",
        "risk_score": 0.72,
        "risk_score_percentage": 72.0,
        "status": "SUCCESS",
        "error": None,
        "input_features": {
            "rainfall_previous_day": 12.5,
            "temperature_previous_day": 29.0,
        },
    }


def test_create_prediction_run_persists_records(db_session):
    run = create_prediction_run(
        db=db_session,
        run_type="SINGLE",
        status="COMPLETED",
        total_predictions=1,
        successful_predictions=1,
        failed_predictions=0,
        predictions=[get_valid_prediction()],
    )

    assert run.id is not None

    retrieved = get_prediction_run(db_session, run.id)

    assert retrieved is not None
    assert retrieved.run_type == "SINGLE"
    assert retrieved.status == "COMPLETED"
    assert len(retrieved.predictions) == 1

    prediction = retrieved.predictions[0]

    assert prediction.location == "Amaravati"
    assert prediction.risk_score == pytest.approx(0.72)
    assert prediction.risk_score_percentage == pytest.approx(72.0)
    assert prediction.input_features["rainfall_previous_day"] == 12.5


def test_prediction_history_and_count(db_session):
    existing_count = get_prediction_history_count(db_session)

    run = create_prediction_run(
        db=db_session,
        run_type="BATCH",
        status="COMPLETED",
        total_predictions=2,
        successful_predictions=2,
        failed_predictions=0,
        predictions=[
            get_valid_prediction(1, "Amaravati"),
            get_valid_prediction(2, "Anantapur"),
        ],
    )

    history = get_prediction_history(db_session, limit=10, offset=0)

    assert any(item.id == run.id for item in history)
    assert get_prediction_history_count(db_session) == existing_count + 1


def test_location_history_is_case_insensitive(db_session):
    existing_location_count = get_predictions_by_location_count(
        db_session,
        " AMARAVATI ",
    )

    run = create_prediction_run(
        db=db_session,
        run_type="BATCH",
        status="COMPLETED",
        total_predictions=2,
        successful_predictions=2,
        failed_predictions=0,
        predictions=[
            get_valid_prediction(1, "Amaravati"),
            get_valid_prediction(2, "Anantapur"),
        ],
    )

    records = get_predictions_by_location(
        db_session,
        location="amaravati",
    )

    matching_records = [
        record for record in records
        if record.run_id == run.id
    ]

    assert len(matching_records) == 1
    assert matching_records[0].location == "Amaravati"

    assert get_predictions_by_location_count(
        db_session,
        " AMARAVATI ",
    ) == existing_location_count + 1


def test_prediction_run_rejects_inconsistent_counts(db_session):
    existing_count = db_session.query(PredictionRun).count()

    run = PredictionRun(
        run_type="SINGLE",
        status="COMPLETED",
        total_predictions=2,
        successful_predictions=1,
        failed_predictions=0,
    )

    db_session.add(run)

    with pytest.raises(IntegrityError):
        db_session.flush()

    db_session.rollback()

    assert db_session.query(PredictionRun).count() == existing_count


def test_prediction_rejects_invalid_risk_percentage(db_session):
    existing_count = db_session.query(PredictionRun).count()

    run = PredictionRun(
        run_type="SINGLE",
        status="COMPLETED",
        total_predictions=1,
        successful_predictions=1,
        failed_predictions=0,
    )

    run.predictions.append(
        RainfallPrediction(
            **{
                **get_valid_prediction(),
                "risk_score_percentage": 120.0,
            }
        )
    )

    db_session.add(run)

    with pytest.raises(IntegrityError):
        db_session.flush()

    db_session.rollback()

    assert db_session.query(PredictionRun).count() == existing_count

def test_create_prediction_run_rolls_back_on_invalid_prediction(db_session):
    existing_count = get_prediction_history_count(db_session)

    invalid_prediction = get_valid_prediction()
    invalid_prediction["risk_score_percentage"] = 120.0

    with pytest.raises(IntegrityError):
        create_prediction_run(
            db=db_session,
            run_type="SINGLE",
            status="COMPLETED",
            total_predictions=1,
            successful_predictions=1,
            failed_predictions=0,
            predictions=[invalid_prediction],
        )

    assert get_prediction_history_count(db_session) == existing_count

