"""Per-photo tonal correction strength for faded edges."""

import sqlalchemy as sa

from alembic import op

revision = "0009_edge_strength"
down_revision = "0008_light_corners"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "regions",
        sa.Column("retouch_edge_strength", sa.Integer(), nullable=False, server_default="100"),
    )


def downgrade() -> None:
    with op.batch_alter_table("regions") as batch:
        batch.drop_column("retouch_edge_strength")
