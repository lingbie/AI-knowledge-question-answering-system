"""认证相关 Schema"""
from datetime import datetime

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

# 中国大陆手机号：1 开头的 11 位数字（注册唯一标识，多租户加分项 6）
PHONE_PATTERN = r"^1[3-9]\d{9}$"


class RegisterRequest(BaseModel):
    """注册请求体：手机号 + 密码 + 用户名（角色恒为 student，管理员仅能由运维创建）"""
    phone: str = Field(
        ...,
        pattern=PHONE_PATTERN,
        description="手机号（11 位，注册唯一标识，可与用户名二选一登录）",
    )
    username: str = Field(..., min_length=2, max_length=50, description="用户名（全局唯一）")
    password: str = Field(..., min_length=6, max_length=128, description="明文密码（至少 6 位）")


class LoginRequest(BaseModel):
    """登录请求体（前端以 JSON 提交）。

    account 字段双通道兼容（多租户加分项 6）：前端传 username 或 account 均可，
    值为 11 位手机号时优先按 phone 查，否则按 username 查（存量 admin/admin123 登录不受影响）。
    """
    username: str = Field(
        ...,
        min_length=1,
        max_length=50,
        validation_alias=AliasChoices("username", "account"),
        description="登录账号：用户名或手机号",
    )
    password: str = Field(..., min_length=1, max_length=128, description="明文密码")


class UserOut(BaseModel):
    """对外暴露的用户信息（不含密码哈希）"""
    model_config = ConfigDict(from_attributes=True)

    id: int
    username: str
    phone: str | None = None
    role: str
    status: str
    created_at: datetime


class TokenResponse(BaseModel):
    """登录成功响应：JWT + 用户信息"""
    access_token: str
    token_type: str = "bearer"
    user: UserOut
