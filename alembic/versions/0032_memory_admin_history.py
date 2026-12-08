"""Persist operational memory write and recall events."""
from alembic import op

revision = "0032_memory_admin_history"
down_revision = "0031_memory_fact_index"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("ALTER TABLE memory_fact_index_job ADD COLUMN IF NOT EXISTS last_error TEXT")
    op.execute("""
        CREATE TABLE IF NOT EXISTS memory_fact_write_event (
            id BIGSERIAL PRIMARY KEY, user_id TEXT NOT NULL, fact_id TEXT NOT NULL,
            schema_path TEXT NOT NULL, action TEXT NOT NULL, revision INTEGER NOT NULL,
            source TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """)
    op.execute("""
        CREATE TABLE IF NOT EXISTS memory_fact_recall_event (
            user_id TEXT NOT NULL, conversation_id TEXT NOT NULL, turn_id TEXT NOT NULL,
            message_id TEXT, mode TEXT NOT NULL, candidates JSONB NOT NULL, used_ids JSONB NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (user_id, conversation_id, turn_id)
        )
    """)
    op.execute("CREATE INDEX IF NOT EXISTS idx_memory_fact_write_user ON memory_fact_write_event (user_id, id DESC)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_memory_fact_write_created ON memory_fact_write_event (created_at)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_memory_fact_recall_user ON memory_fact_recall_event (user_id, created_at DESC)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_memory_fact_recall_created ON memory_fact_recall_event (created_at)")


def downgrade():
    op.drop_table("memory_fact_recall_event")
    op.drop_table("memory_fact_write_event")
    op.drop_column("memory_fact_index_job", "last_error")
