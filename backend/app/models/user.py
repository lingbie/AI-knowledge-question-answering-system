"""用户模型"""
from datetime import datetime

from sqlalchemy import DateTime, Enum, String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class User(Base):
    """用户表：student（普通学生）/ admin（管理员）"""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(50), unique=True, index=True, nullable=False, comment="用户名")
    phone: Mapped[str | None] = mapped_column(
        String(20), unique=True, index=True, nullable=True,
        comment="手机号（多租户注册唯一标识，可与用户名二选一登录；存量用户为 NULL）",
    )
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False, comment="bcrypt 密码哈希")
    role: Mapped[str] = mapped_column(
        Enum("student", "admin", name="user_role"), default="student", nullable=False, comment="角色"
    )
    status: Mapped[str] = mapped_column(
        Enum("active", "disabled", name="user_status"), default="active", nullable=False, comment="状态"
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), nullable=False)

    def __repr__(self) -> str:
        return f"<User id={self.id} username={self.username} role={self.role}>"
