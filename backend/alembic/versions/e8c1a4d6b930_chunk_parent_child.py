"""document_chunks 父子双层结构（chunk_type / parent_chunk_id）

加分项 P0-1：Parent（768 token）用于答案生成上下文，Child（256 token）用于检索匹配，
仅 Child 建向量与 BM25 索引。存量单层 chunk 全部默认标为 child 且 parent_chunk_id 为 NULL，
检索与上下文行为与单层时代完全一致（Parent 扩展对无父块命中原样透传）。

Revision ID: e8c1a4d6b930
Revises: b7e2f4a19c03
Create Date: 2026-11-14 12:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'e8c1a4d6b930'
down_revision: Union[str, Sequence[str], None] = 'b7e2f4a19c03'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        'document_chunks',
        sa.Column(
            'chunk_type',
            sa.Enum('parent', 'child', name='chunk_type'),
            server_default='child',
            nullable=False,
            comment='双层结构层级：parent=答案上下文块，child=检索匹配块',
        ),
    )
    op.add_column(
        'document_chunks',
        sa.Column(
            'parent_chunk_id',
            sa.Integer(),
            sa.ForeignKey('document_chunks.id', ondelete='CASCADE'),
            nullable=True,
            comment='父块 id（仅 child 有值）；检索命中 child 后由此回查 parent 组装答案上下文',
        ),
    )
    op.create_index('idx_chunks_parent', 'document_chunks', ['parent_chunk_id'])


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index('idx_chunks_parent', table_name='document_chunks')
    op.drop_column('document_chunks', 'parent_chunk_id')
    op.drop_column('document_chunks', 'chunk_type')
    sa.Enum(name='chunk_type').drop(op.get_bind(), checkfirst=True)
