
"""add longitude range constraint

Revision ID: a9179587baa5
Revises: 952a2c1a1c5c
Create Date: 2026-12-01 18:52:47.717528
"""

from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
revision: str = "a9179587baa5"
down_revision: Union[str, Sequence[str], None] = "952a2c1a1c5c"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add longitude range constraint."""

    op.create_check_constraint(
        "ck_rainfall_predictions_longitude",
        "rainfall_predictions",
        "longitude IS NULL OR (longitude >= -180 AND longitude <= 180)",
    )


def downgrade() -> None:
    """Remove longitude range constraint."""

    op.drop_constraint(
        "ck_rainfall_predictions_longitude",
        "rainfall_predictions",
        type_="check",
    )
