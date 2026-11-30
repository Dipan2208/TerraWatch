
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.db.session import SessionLocal
from backend.app.db.crud import (
    create_prediction_run,
    get_prediction_run,
    get_prediction_history,
    get_prediction_history_count,
)


def test_crud_operations():
    db = SessionLocal()

    try:
        run = create_prediction_run(
            db=db,
            run_type="SINGLE",
            status="COMPLETED",
            total_predictions=1,
            successful_predictions=1,
            failed_predictions=0,
            predictions=[
                {
                    "record_number": 1,
                    "model": "TerraWatch-Test",
                    "prediction_target": "Next-day heavy rainfall",
                    "risk_score": 0.72,
                    "risk_score_percentage": 72.0,
                    "status": "SUCCESS",
                    "input_features": {
                        "rainfall_previous_day": 12.5,
                        "temperature_previous_day": 29.0,
                    },
                }
            ],
        )

        print("CREATE: SUCCESS")
        print("Created run ID:", run.id)

        retrieved = get_prediction_run(db, run.id)

        assert retrieved is not None
        assert len(retrieved.predictions) == 1

        print("READ BY ID: SUCCESS")
        print("Stored risk score:", retrieved.predictions[0].risk_score)

        history = get_prediction_history(db, limit=10)

        assert any(item.id == run.id for item in history)

        print("READ HISTORY: SUCCESS")

        count = get_prediction_history_count(db)

        assert count >= 1

        print("COUNT: SUCCESS")
        print("Total prediction runs:", count)

    finally:
        db.close()


if __name__ == "__main__":
    test_crud_operations()
