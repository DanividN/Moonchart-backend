"""Email confirmation, password recovery and revocable sessions."""
from alembic import op
import sqlalchemy as sa

revision = "10ad714cec01"
down_revision = "a4c9f8b21d10"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("users", sa.Column("email_verified", sa.Boolean(), nullable=False, server_default=sa.false()))
    for name in ("verification", "recovery"):
        op.add_column("users", sa.Column(name + "_hash", sa.String()))
        op.create_unique_constraint("uq_users_" + name + "_hash", "users", [name + "_hash"])
        op.add_column("users", sa.Column(name + "_expires", sa.DateTime()))
    op.create_table("login_sessions",
        sa.Column("token_hash", sa.String(), primary_key=True),
        sa.Column("user_id", sa.Uuid(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("expires_at", sa.DateTime(), nullable=False))
    op.create_index("ix_login_sessions_user_id", "login_sessions", ["user_id"])
    op.create_index("ix_login_sessions_expires_at", "login_sessions", ["expires_at"])


def downgrade():
    op.drop_table("login_sessions")
    for name in ("verification", "recovery"):
        op.drop_column("users", name + "_expires")
        op.drop_column("users", name + "_hash")
    op.drop_column("users", "email_verified")
