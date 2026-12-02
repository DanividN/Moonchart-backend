"""Add owner_id to audio tables and chart_data to projects

Revision ID: a4c9f8b21d10
Revises: df9a47f5d47d
Create Date: 2026-12-02 10:04:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = 'a4c9f8b21d10'
down_revision: Union[str, Sequence[str], None] = 'df9a47f5d47d'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('projects', sa.Column('chart_data', postgresql.JSONB(astext_type=sa.Text()), nullable=True))

    op.add_column('audio_assets', sa.Column('owner_id', sa.UUID(), nullable=True))
    op.create_index(op.f('ix_audio_assets_owner_id'), 'audio_assets', ['owner_id'], unique=False)
    op.create_foreign_key('fk_audio_assets_owner_id_users', 'audio_assets', 'users', ['owner_id'], ['id'])

    op.add_column('processing_jobs', sa.Column('owner_id', sa.UUID(), nullable=True))
    op.create_index(op.f('ix_processing_jobs_owner_id'), 'processing_jobs', ['owner_id'], unique=False)
    op.create_foreign_key('fk_processing_jobs_owner_id_users', 'processing_jobs', 'users', ['owner_id'], ['id'])


def downgrade() -> None:
    op.drop_constraint('fk_processing_jobs_owner_id_users', 'processing_jobs', type_='foreignkey')
    op.drop_index(op.f('ix_processing_jobs_owner_id'), table_name='processing_jobs')
    op.drop_column('processing_jobs', 'owner_id')

    op.drop_constraint('fk_audio_assets_owner_id_users', 'audio_assets', type_='foreignkey')
    op.drop_index(op.f('ix_audio_assets_owner_id'), table_name='audio_assets')
    op.drop_column('audio_assets', 'owner_id')

    op.drop_column('projects', 'chart_data')
