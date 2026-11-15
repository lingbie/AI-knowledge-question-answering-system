"""多租户：users.phone 手机号账号 + knowledge_bases.visibility 可见性隔离（加分项 6）

Revision ID: c6d9e2a4f701
Revises: e8c1a4d6b930
Create Date: 2026-11-14 00:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'c6d9e2a4f701'
down_revision: Union[str, Sequence[str], None] = 'e8c1a4d6b930'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema.

    1. users.phone：手机号注册唯一标识（唯一、可空——存量用户与管理员账号 admin 无手机号）
    2. knowledge_bases.visibility：public / private，server_default='public'
       存量库迁移策略（用户已确认）：全部标 public（保持现状「读全开」语义），owner 归 admin 用户
    """
    # 1) users.phone
    op.add_column(
        'users',
        sa.Column(
            'phone', sa.String(length=20), nullable=True,
            comment='手机号（多租户注册唯一标识，可与用户名二选一登录；存量用户为 NULL）',
        ),
    )
    op.create_index(op.f('ix_users_phone'), 'users', ['phone'], unique=True)

    # 2) knowledge_bases.visibility
    op.add_column(
        'knowledge_bases',
        sa.Column(
            'visibility', sa.Enum('public', 'private', name='kb_visibility'),
            server_default='public', nullable=False,
            comment='可见性：public=所有登录用户可读并参与「全部知识库」检索，private=仅创建者与管理员',
        ),
    )

    # 存量库归属收敛：owner_id 为 NULL 的库归 admin（无 admin 用户时保持 NULL，仅管理员语义不变）
    bind = op.get_bind()
    bind.execute(sa.text(
        """
        UPDATE knowledge_bases
        SET owner_id = (SELECT id FROM users WHERE role = 'admin' ORDER BY id LIMIT 1)
        WHERE owner_id IS NULL
          AND EXISTS (SELECT 1 FROM users WHERE role = 'admin')
        """
    ))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column('knowledge_bases', 'visibility')
    op.drop_index(op.f('ix_users_phone'), table_name='users')
    op.drop_column('users', 'phone')
