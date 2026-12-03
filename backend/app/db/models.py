
from datetime import date, datetime

from sqlalchemy import (
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.db.base import Base


class PredictionRun(Base):
    """Stores metadata for a single, batch, or live prediction run."""

    __tablename__ = "prediction_runs"

    __table_args__ = (
        CheckConstraint(
            "run_type IN ('SINGLE', 'BATCH', 'LIVE')",
            name="ck_prediction_runs_run_type",
        ),
        CheckConstraint(
            "status IN ('COMPLETED', 'PARTIAL', 'FAILED')",
            name="ck_prediction_runs_status",
        ),
        CheckConstraint(
            "total_predictions >= 0",
            name="ck_prediction_runs_total_predictions",
        ),
        CheckConstraint(
            "successful_predictions >= 0",
            name="ck_prediction_runs_successful_predictions",
        ),
        CheckConstraint(
            "failed_predictions >= 0",
            name="ck_prediction_runs_failed_predictions",
        ),
        CheckConstraint(
            "total_predictions = successful_predictions + failed_predictions",
            name="ck_prediction_runs_prediction_counts",
        ),
        Index(
            "ix_prediction_runs_created_at",
            text("created_at DESC"),
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)

    run_type: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )

    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )

    total_predictions: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )

    successful_predictions: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )

    failed_predictions: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    predictions: Mapped[list["RainfallPrediction"]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
    )


class RainfallPrediction(Base):
    """Stores an individual rainfall-risk prediction result."""

    __tablename__ = "rainfall_predictions"

    __table_args__ = (
        UniqueConstraint(
            "run_id",
            "record_number",
            name="uq_rainfall_predictions_run_record",
        ),
        CheckConstraint(
            "record_number >= 1",
            name="ck_rainfall_predictions_record_number",
        ),
        CheckConstraint(
            "latitude IS NULL OR (latitude >= -90 AND latitude <= 90)",
            name="ck_rainfall_predictions_latitude",
        ),
        CheckConstraint(
            "longitude IS NULL OR (longitude >= -180 AND longitude <= 180)",
            name="ck_rainfall_predictions_longitude",
        ),
        CheckConstraint(
            "status IN ('SUCCESS', 'FAILED')",
            name="ck_rainfall_predictions_status",
        ),
        CheckConstraint(
            "risk_score IS NULL OR "
            "(risk_score >= 0 AND risk_score <= 1)",
            name="ck_rainfall_predictions_risk_score",
        ),
        CheckConstraint(
            "risk_score_percentage IS NULL OR "
            "(risk_score_percentage >= 0 AND risk_score_percentage <= 100)",
            name="ck_rainfall_predictions_risk_score_percentage",
        ),
        Index(
            "ix_rainfall_predictions_location_issue_date",
            "location",
            "issue_date",
        ),
        Index(
            "ix_rainfall_predictions_lower_location_issue_date",
            func.lower(text("location")),
            text("issue_date DESC"),
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)

    run_id: Mapped[int] = mapped_column(
        ForeignKey("prediction_runs.id", ondelete="CASCADE"),
        nullable=False,
    )

    record_number: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    location: Mapped[str | None] = mapped_column(
        String(150),
        nullable=True,
    )

    latitude: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    longitude: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    issue_date: Mapped[date | None] = mapped_column(
        Date,
        nullable=True,
    )

    model: Mapped[str | None] = mapped_column(
        String(150),
        nullable=True,
    )

    prediction_target: Mapped[str | None] = mapped_column(
        String(250),
        nullable=True,
    )

    risk_score: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    risk_score_percentage: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )

    error: Mapped[str | None] = mapped_column(
        String(1000),
        nullable=True,
    )

    input_features: Mapped[dict | None] = mapped_column(
        JSONB,
        nullable=True,
    )

    run: Mapped["PredictionRun"] = relationship(
        back_populates="predictions",
    )
