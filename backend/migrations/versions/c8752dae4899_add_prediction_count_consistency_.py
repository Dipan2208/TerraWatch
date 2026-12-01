
"""add prediction count consistency constraint

Revision ID: c8752dae4899
Revises: dd1e6a4111bf
Create Date: 2026-12-01 18:38:33.973276
"""

from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
revision: str = "c8752dae4899"
down_revision: Union[str, Sequence[str], None] = "dd1e6a4111bf"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add prediction count consistency constraint."""

    op.create_check_constraint(
        "ck_prediction_runs_prediction_counts",
        "prediction_runs",
        "total_predictions = successful_predictions + failed_predictions",
    )


def downgrade() -> None:
    """Remove prediction count consistency constraint."""

    op.drop_constraint(
        "ck_prediction_runs_prediction_counts",
        "prediction_runs",
        type_="check",
    )
