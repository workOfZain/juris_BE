"""add matter tasks and hearings

Revision ID: d91c8e7a2b44
Revises: c3d8e12a9f01
"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "d91c8e7a2b44"
down_revision: Union[str, Sequence[str], None] = "c3d8e12a9f01"
branch_labels = None
depends_on = None

def upgrade() -> None:
    op.create_table("work_items",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("owner_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("matter_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("kind", sa.String(20), nullable=False), sa.Column("title", sa.String(255), nullable=False),
        sa.Column("description", sa.Text()), sa.Column("status", sa.String(20), nullable=False, server_default="open"),
        sa.Column("priority", sa.String(20), nullable=False, server_default="medium"),
        sa.Column("due_at", sa.DateTime(timezone=True)), sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["owner_id"], ["users.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["matter_id"], ["matters.id"], ondelete="CASCADE"))
    op.create_index("ix_work_items_owner_id", "work_items", ["owner_id"])
    op.create_index("ix_work_items_matter_id", "work_items", ["matter_id"])
    op.create_index("ix_work_items_kind", "work_items", ["kind"])

def downgrade() -> None:
    op.drop_table("work_items")
