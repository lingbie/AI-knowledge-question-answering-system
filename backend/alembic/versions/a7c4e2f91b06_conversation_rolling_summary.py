"""多轮上下文滚动摘要：conversations.summary + summary_upto_message_id

- summary：早期对话压缩摘要（Text，可空）
- summary_upto_message_id：摘要已覆盖到的最后一条消息 id（增量更新游标，可空）
- 均为可空列，存量会话不受影响（首次超出历史窗口时自动生成摘要）

Revision ID: a7c4e2f91b06
Revises: f8a3b7c91d52
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "a7c4e2f91b06"
down_revision: Union[str, Sequence[str], None] = "f8a3b7c91d52"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "conversations",
        sa.Column(
            "summary", sa.Text(), nullable=True,
            comment="滚动摘要：历史超出上下文窗口的早期对话压缩结果，供多轮生成理解上下文",
        ),
    )
    op.add_column(
        "conversations",
        sa.Column(
            "summary_upto_message_id", sa.Integer(), nullable=True,
            comment="滚动摘要已覆盖到的最后一条消息 id（增量更新的游标）",
        ),
    )


def downgrade() -> None:
    op.drop_column("conversations", "summary_upto_message_id")
    op.drop_column("conversations", "summary")
