"""Shimmer amplitude/speed: pixels -> fractions of the frame width (resolution-independent)

Revision ID: 5a1f0c9e2b3d
Revises: 4e15636012dd
"""
import sqlalchemy as sa
from alembic import op

from app.services.data_migrations import shimmer_to_fractions, shimmer_to_pixels

revision = "5a1f0c9e2b3d"
down_revision = "4e15636012dd"
branch_labels = None
depends_on = None

projects = sa.table("projects", sa.column("id", sa.String), sa.column("data", sa.JSON))
approvals = sa.table("approvals", sa.column("project_id", sa.String), sa.column("stage", sa.String),
                     sa.column("config_hash", sa.String))


def _apply(fn):
    conn = op.get_bind()
    for pid, data in conn.execute(sa.select(projects.c.id, projects.c.data)).all():
        new, hashes = fn(data or {})
        if new is data:
            continue
        conn.execute(projects.update().where(projects.c.id == pid).values(data=new))
        for old, newh in hashes.items():
            conn.execute(approvals.update().where(approvals.c.project_id == pid, approvals.c.stage == "preview",
                                                  approvals.c.config_hash == old).values(config_hash=newh))


def upgrade():
    _apply(shimmer_to_fractions)


def downgrade():
    _apply(shimmer_to_pixels)
