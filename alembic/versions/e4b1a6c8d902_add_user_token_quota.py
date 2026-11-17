"""add per-user monthly token quota

Revision ID: e4b1a6c8d902
Revises: d91c8e7a2b44
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "e4b1a6c8d902"
down_revision: Union[str, Sequence[str], None] = "d91c8e7a2b44"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("users", sa.Column("token_limit", sa.Integer(), nullable=True))
    op.add_column(
        "users",
        sa.Column("tokens_used", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column("users", sa.Column("token_period_start", sa.Date(), nullable=True))


def downgrade() -> None:
    op.drop_column("users", "token_period_start")
    op.drop_column("users", "tokens_used")
    op.drop_column("users", "token_limit")
