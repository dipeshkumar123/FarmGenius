"""supabase identity link

Adds ``users.supabase_user_id`` so a Supabase Auth account maps to one profile.

Revision ID: 9a2b3c4d5e6f
Revises: 8f1c2d3e4a5b
Create Date: 2026-12-09 12:00:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "9a2b3c4d5e6f"
down_revision: Union[str, None] = "8f1c2d3e4a5b"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("users", sa.Column("supabase_user_id", sa.String(length=64), nullable=True))
    op.create_index(
        op.f("ix_users_supabase_user_id"),
        "users",
        ["supabase_user_id"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index(op.f("ix_users_supabase_user_id"), table_name="users")
    op.drop_column("users", "supabase_user_id")
