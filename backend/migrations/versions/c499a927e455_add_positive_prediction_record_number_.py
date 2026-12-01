
"""add positive prediction record number constraint

Revision ID: c499a927e455
Revises: c8752dae4899
Create Date: 2026-12-01 18:43:57.223939
"""

from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
revision: str = "c499a927e455"
down_revision: Union[str, Sequence[str], None] = "c8752dae4899"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add positive record number constraint."""

    op.create_check_constraint(
        "ck_rainfall_predictions_record_number",
        "rainfall_predictions",
        "record_number >= 1",
    )


def downgrade() -> None:
    """Remove positive record number constraint."""

    op.drop_constraint(
        "ck_rainfall_predictions_record_number",
        "rainfall_predictions",
        type_="check",
    )
