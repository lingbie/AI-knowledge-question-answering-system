"""knowledge base version log（版本管理落地：把 kb.version 计数器升级为可追溯流水）

Revision ID: b7e2f4a19c03
Revises: 5c48ad1e7f02
Create Date: 2026-11-07 23:40:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'b7e2f4a19c03'
down_revision: Union[str, Sequence[str], None] = '5c48ad1e7f02'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        'kb_version_logs',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('kb_id', sa.Integer(), nullable=False, comment='所属知识库'),
        sa.Column('version', sa.Integer(), nullable=False, comment='本次变更后的版本号'),
        sa.Column('prev_version', sa.Integer(), nullable=False, comment='变更前的版本号（建库为 0）'),
        sa.Column(
            'action',
            sa.Enum('create', 'document_add', 'document_delete', 'reindex', name='kb_version_action'),
            nullable=False,
            comment='变更类型',
        ),
        sa.Column(
            'document_id', sa.Integer(), nullable=True,
            comment='关联文档；文档已删除后置 NULL，摘要仍保留在 detail',
        ),
        sa.Column(
            'detail', sa.String(length=500), nullable=False,
            comment='变更摘要（文件名 / 片段数 / 失败原因等）',
        ),
        sa.Column(
            'operator_id', sa.Integer(), nullable=True,
            comment='操作者；后台任务无请求上下文时为 NULL',
        ),
        sa.Column('created_at', sa.DateTime(), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(['document_id'], ['documents.id'], ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['kb_id'], ['knowledge_bases.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['operator_id'], ['users.id'], ondelete='SET NULL'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('kb_id', 'version', name='uq_kb_version_logs'),
    )
    op.create_index(op.f('ix_kb_version_logs_kb_id'), 'kb_version_logs', ['kb_id'], unique=False)

    # 存量库基线：为每个已有知识库补一条 create 流水，落在它「当前版本号」上，
    # 这样后续的 v+1 递增不会与基线撞唯一约束；用 knowledge_bases.created_at 作时间，
    # 使前端时间线的首个节点就是建库时间，而不是本次迁移的执行时间。
    bind = op.get_bind()
    bind.execute(sa.text(
        """
        INSERT INTO kb_version_logs
            (kb_id, version, prev_version, action, detail, operator_id, created_at)
        SELECT k.id, k.version, 0, 'create',
               CONCAT('迁移前已存在的知识库，当前版本 v', k.version, '（历史变更未记录）'),
               k.owner_id, k.created_at
        FROM knowledge_bases k
        WHERE NOT EXISTS (
            SELECT 1 FROM kb_version_logs v WHERE v.kb_id = k.id AND v.version = k.version
        )
        """
    ))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(op.f('ix_kb_version_logs_kb_id'), table_name='kb_version_logs')
    op.drop_table('kb_version_logs')
