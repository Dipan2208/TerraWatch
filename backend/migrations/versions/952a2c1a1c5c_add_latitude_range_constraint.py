
"""add latitude range constraint

Revision ID: 952a2c1a1c5c
Revises: c499a927e455
Create Date: 2026-12-01 18:47:50.883063
"""

from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
revision: str = "952a2c1a1c5c"
down_revision: Union[str, Sequence[str], None] = "c499a927e455"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add latitude range constraint."""

    op.create_check_constraint(
        "ck_rainfall_predictions_latitude",
        "rainfall_predictions",
        "latitude IS NULL OR (latitude >= -90 AND latitude <= 90)",
    )


def downgrade() -> None:
    """Remove latitude range constraint."""

    op.drop_constraint(
        "ck_rainfall_predictions_latitude",
        "rainfall_predictions",
        type_="check",
    )
