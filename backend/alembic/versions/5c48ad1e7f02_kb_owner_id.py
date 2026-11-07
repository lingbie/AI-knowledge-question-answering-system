"""knowledge base owner_id（权限区分落地）

Revision ID: 5c48ad1e7f02
Revises: 3a1f6c0d2be4
Create Date: 2026-11-07 22:10:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '5c48ad1e7f02'
down_revision: Union[str, Sequence[str], None] = '3a1f6c0d2be4'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        'knowledge_bases',
        sa.Column(
            'owner_id', sa.Integer(), nullable=True,
            comment='创建者；NULL 为无主库（建库者已注销或迁移前存量），仅管理员可管理',
        ),
    )
    op.create_index(
        op.f('ix_knowledge_bases_owner_id'), 'knowledge_bases', ['owner_id'], unique=False
    )
    op.create_foreign_key(
        'fk_knowledge_bases_owner_id', 'knowledge_bases', 'users',
        ['owner_id'], ['id'], ondelete='SET NULL',
    )

    # 存量库回填：现有 12 本教材库均由管理员通过脚本/页面建立，归首个管理员。
    # 否则它们全部落成“无主库”（owner_id=NULL），与“建库者已注销”的真无主情况混为一谈，
    # 列表页也无法展示创建者；NULL 应只用于用户被删（SET NULL）后的真实无主库。
    bind = op.get_bind()
    admin_id = bind.execute(
        sa.text("SELECT id FROM users WHERE role = 'admin' ORDER BY id LIMIT 1")
    ).scalar()
    if admin_id is not None:
        bind.execute(
            sa.text("UPDATE knowledge_bases SET owner_id = :aid WHERE owner_id IS NULL"),
            {'aid': admin_id},
        )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_constraint('fk_knowledge_bases_owner_id', 'knowledge_bases', type_='foreignkey')
    op.drop_index(op.f('ix_knowledge_bases_owner_id'), table_name='knowledge_bases')
    op.drop_column('knowledge_bases', 'owner_id')
