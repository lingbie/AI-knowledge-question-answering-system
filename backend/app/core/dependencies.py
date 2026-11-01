"""FastAPI 公共依赖

提供 JWT 认证相关依赖：
- get_current_user：解析 Authorization: Bearer <token>，返回当前用户 ORM 对象
- get_current_active_user：在上者基础上校验账号未被禁用
- require_admin：仅允许管理员访问

约定：token 载荷 sub=用户 id，额外声明 role。
"""
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import decode_access_token
from app.models import User

# auto_error=False：自行处理缺失/非法 token，返回统一的 401 文案
_bearer = HTTPBearer(auto_error=False, description="JWT Bearer Token")

_CREDENTIALS_EXC = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="未提供有效的登录凭证",
    headers={"WWW-Authenticate": "Bearer"},
)


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    db: Session = Depends(get_db),
) -> User:
    """从 JWT 解析出当前用户。token 缺失/过期/非法或用户不存在均返回 401。"""
    if credentials is None or not credentials.credentials:
        raise _CREDENTIALS_EXC

    payload = decode_access_token(credentials.credentials)
    if payload is None:
        raise _CREDENTIALS_EXC

    sub = payload.get("sub")
    if not sub:
        raise _CREDENTIALS_EXC

    try:
        user_id = int(sub)
    except (TypeError, ValueError):
        raise _CREDENTIALS_EXC

    user = db.get(User, user_id)
    if user is None:
        raise _CREDENTIALS_EXC
    return user


def get_current_active_user(current_user: User = Depends(get_current_user)) -> User:
    """校验账号状态为 active，否则返回 403。"""
    if current_user.status != "active":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="账号已被禁用，请联系管理员",
        )
    return current_user


def require_admin(current_user: User = Depends(get_current_active_user)) -> User:
    """仅允许管理员访问的接口依赖。"""
    if current_user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="需要管理员权限",
        )
    return current_user
