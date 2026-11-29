
import sys
from pathlib import Path

from functools import lru_cache

# --------------------------------------------------
# PROJECT PATH
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_CODE_PATH = (
    PROJECT_ROOT
    / "ml"
    / "src"
    / "models"
)

if str(MODEL_CODE_PATH) not in sys.path:
    sys.path.insert(0, str(MODEL_CODE_PATH))


# --------------------------------------------------
# LOAD INFERENCE MODULE
# --------------------------------------------------

from predict_rainfall_risk import (
    load_model,
    predict_risk,
    predict_batch,
)


# --------------------------------------------------
# MODEL SERVICE
# --------------------------------------------------

@lru_cache(maxsize=1)
def get_model_metadata():
    """Return metadata for the loaded TerraWatch model."""

    _, metadata = load_model()

    return metadata


def generate_rainfall_prediction(features: dict):
    """Generate a single rainfall-risk prediction."""

    return predict_risk(features)


def generate_batch_predictions(records: list[dict]):
    """Generate rainfall-risk predictions for multiple records."""

    return predict_batch(records)
