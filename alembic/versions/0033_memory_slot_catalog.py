"""Persist the published memory slot catalog."""
import json

import sqlalchemy as sa
from alembic import op

from app.memory.slot_catalog import TABLE_DDL, seed_document

revision = "0033_memory_slot_catalog"
down_revision = "0032_memory_admin_history"
branch_labels = None
depends_on = None


def upgrade():
    op.execute(TABLE_DDL)
    op.execute(sa.text("""
        INSERT INTO memory_slot_catalog (revision, document)
        VALUES (1, CAST(:document AS JSONB)) ON CONFLICT (singleton) DO NOTHING
    """).bindparams(sa.bindparam("document", json.dumps(seed_document()), literal_execute=True)))


def downgrade():
    op.drop_table("memory_slot_catalog")
