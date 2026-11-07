"""conversation kb_id nullable（全库会话）

Revision ID: 3a1f6c0d2be4
Revises: 7f9bdf496968
Create Date: 2026-11-07 21:30:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '3a1f6c0d2be4'
down_revision: Union[str, Sequence[str], None] = '7f9bdf496968'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    # 问答页「全部知识库（不限定）」提问也要落会话，故 kb_id 需可空（NULL=全库会话）。
    # MySQL 的 MODIFY 会重述整列定义，因此同时补上 comment，避免注释被清空。
    op.alter_column(
        'conversations', 'kb_id',
        existing_type=sa.Integer(),
        nullable=True,
        existing_comment=None,
        comment='所属知识库；NULL 表示「全部知识库」不限定',
    )


def downgrade() -> None:
    """Downgrade schema."""
    # 旧约束下全库会话无法存在：先删除这些会话（messages 随 FK 级联删除），再恢复 NOT NULL。
    op.execute('DELETE FROM conversations WHERE kb_id IS NULL')
    op.alter_column(
        'conversations', 'kb_id',
        existing_type=sa.Integer(),
        nullable=False,
        existing_comment='所属知识库；NULL 表示「全部知识库」不限定',
        comment=None,
    )
