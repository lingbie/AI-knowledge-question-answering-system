"""知识库名称唯一性收窄：全局唯一 -> 同一创建者内唯一

- 去掉 name 列的全局 unique 索引（名为 name）
- 增加 (owner_id, name) 联合唯一约束：不同用户可建同名私有库，
  同一用户（含无主库 NULL 之外的场景）仍不可重名
- owner_id 为 NULL 的无主库不参与唯一约束（MySQL 对 NULL 不判重），
  与模型注释一致：无主库只归管理员，不应阻塞任何人的新库名
- 存量数据各名称本就全局唯一，收窄约束必然满足

Revision ID: f8a3b7c91d52
Revises: c6d9e2a4f701
"""
from alembic import op

revision = "f8a3b7c91d52"
down_revision = "c6d9e2a4f701"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_index("name", table_name="knowledge_bases")
    op.create_unique_constraint(
        "uq_kb_owner_name", "knowledge_bases", ["owner_id", "name"]
    )


def downgrade() -> None:
    op.drop_constraint("uq_kb_owner_name", "knowledge_bases", type_="unique")
    op.create_index("name", "knowledge_bases", ["name"], unique=True)
