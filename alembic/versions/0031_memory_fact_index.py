"""Queue confirmed-fact index updates and backfill existing facts."""
from alembic import op

revision = "0031_memory_fact_index"
down_revision = "0030_memory_facts"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""
        CREATE TABLE IF NOT EXISTS memory_fact_index_job (
            fact_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            token UUID NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            available_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """)
    op.execute("""
        CREATE INDEX IF NOT EXISTS idx_memory_fact_index_due
        ON memory_fact_index_job (available_at, fact_id)
    """)
    op.execute("""
        INSERT INTO memory_fact_index_job (fact_id, user_id, token)
        SELECT fact_id, user_id, fact_id::uuid
        FROM memory_fact WHERE data->>'status' = 'active'
        ON CONFLICT (fact_id) DO NOTHING
    """)


def downgrade():
    op.drop_table("memory_fact_index_job")
