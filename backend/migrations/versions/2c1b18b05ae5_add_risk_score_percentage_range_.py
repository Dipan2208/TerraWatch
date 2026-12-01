"""add risk score percentage range constraint

Revision ID: 2c1b18b05ae5
Revises: a9179587baa5
Create Date: 2026-12-01 18:56:45.599026
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '2c1b18b05ae5'
down_revision: Union[str, Sequence[str], None] = 'a9179587baa5'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_check_constraint(
        constraint_name="ck_rainfall_predictions_risk_score_percentage",
        table_name="rainfall_predictions",
        condition=sa.text(
            "risk_score_percentage IS NULL OR "
            "(risk_score_percentage >= 0 AND risk_score_percentage <= 100)"
        ),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_constraint(
        constraint_name="ck_rainfall_predictions_risk_score_percentage",
        table_name="rainfall_predictions",
        type_="check",
    )
