"""FastAPI 公共依赖

提供 JWT 认证相关依赖：
- get_current_user：解析 Authorization: Bearer <token>，返回当前用户 ORM 对象
- get_current_active_user：在上者基础上校验账号未被禁用
- require_admin：仅允许管理员访问

知识库归属权限（缺陷修复：原“权限区分”只在会话/反馈层生效）：
- can_manage_kb / assert_kb_manageable：写操作（上传/删文档/重建索引/删库）仅限创建者与管理员
  读操作（列表/详情/文档列表/索引状态）仍对所有登录用户开放（检索只读，未引入可见性字段）

约定：token 载荷 sub=用户 id，额外声明 role。
"""
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import decode_access_token
from app.models import KnowledgeBase, User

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


def can_manage_kb(kb: KnowledgeBase, user: User) -> bool:
    """当前用户是否可管理该知识库：管理员一律放行；否则仅创建者本人。

    无主库（owner_id 为 NULL：建库者已注销或本次迁移前的存量库）只归管理员。
    """
    if user.role == "admin":
        return True
    return kb.owner_id is not None and kb.owner_id == user.id


def assert_kb_manageable(kb: KnowledgeBase, user: User) -> None:
    """写操作归属校验：不满足 can_manage_kb 则 403（不降级为 404，便于前端给出明确提示）。"""
    if not can_manage_kb(kb, user):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"无权管理知识库「{kb.name}」：仅创建者本人与管理员可上传、删除或重建索引",
        )
