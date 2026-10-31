"""认证相关 Schema"""
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class LoginRequest(BaseModel):
    """登录请求体（前端以 JSON 提交）"""
    username: str = Field(..., min_length=1, max_length=50, description="用户名")
    password: str = Field(..., min_length=1, max_length=128, description="明文密码")


class UserOut(BaseModel):
    """对外暴露的用户信息（不含密码哈希）"""
    model_config = ConfigDict(from_attributes=True)

    id: int
    username: str
    role: str
    status: str
    created_at: datetime


class TokenResponse(BaseModel):
    """登录成功响应：JWT + 用户信息"""
    access_token: str
    token_type: str = "bearer"
    user: UserOut
