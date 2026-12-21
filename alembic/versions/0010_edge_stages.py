"""Split the previous combined edge repair into three switches."""

import sqlalchemy as sa

from alembic import op

revision = "0010_edge_stages"
down_revision = "0009_edge_strength"
branch_labels = None
depends_on = None


def upgrade() -> None:
    for name in ("retouch_edge_fade", "retouch_scanner_frame"):
        op.add_column("regions", sa.Column(name, sa.Boolean(), nullable=False,
                                           server_default=sa.false()))
    op.execute("UPDATE regions SET retouch_edge_fade = true, retouch_scanner_frame = true "
               "WHERE retouch_light_corners")


def downgrade() -> None:
    with op.batch_alter_table("regions") as batch:
        batch.drop_column("retouch_edge_fade")
        batch.drop_column("retouch_scanner_frame")
