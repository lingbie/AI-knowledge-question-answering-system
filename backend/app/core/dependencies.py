"""FastAPI 公共依赖

提供 JWT 认证相关依赖：
- get_current_user：解析 Authorization: Bearer <token>，返回当前用户 ORM 对象
- get_current_active_user：在上者基础上校验账号未被禁用
- require_admin：仅允许管理员访问

知识库归属权限：
- can_manage_kb / assert_kb_manageable：写操作（上传/删文档/重建索引/删库）仅限创建者与管理员
- can_view_kb / assert_kb_visible：读操作可见性隔离（多租户，加分项 6）
  public 库对所有登录用户可读；private 库仅创建者与管理员可见
- get_public_kb_ids / get_visible_kb_ids：供检索层做「全部知识库」范围收敛
  （"全部" = 全部公共库；普通用户追加自己的私有库；管理员为全部库）

约定：token 载荷 sub=用户 id，额外声明 role。
"""
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import or_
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


def can_view_kb(kb: KnowledgeBase, user: User) -> bool:
    """当前用户是否可见该知识库（读权限，多租户隔离加分项 6）：

    - 管理员：全部可见
    - public 库：所有登录用户可见
    - private 库：仅创建者本人（无主私有库只归管理员）
    """
    if user.role == "admin":
        return True
    if kb.visibility == "public":
        return True
    return kb.owner_id is not None and kb.owner_id == user.id


def assert_kb_visible(kb: KnowledgeBase, user: User) -> None:
    """读操作可见性校验：不满足 can_view_kb 则 403（明确提示私有库不可见）。"""
    if not can_view_kb(kb, user):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"无权访问私有知识库「{kb.name}」：仅创建者本人与管理员可见",
        )


def get_public_kb_ids(db: Session) -> list[int]:
    """全部公共库 id 列表：检索「全部知识库」模式的默认范围（私有库不召回）。"""
    return [row[0] for row in db.query(KnowledgeBase.id).filter(KnowledgeBase.visibility == "public").all()]


def get_visible_kb_ids(db: Session, user: User) -> list[int]:
    """当前用户可见的全部库 id 列表：public + 本人私有（管理员为全部库）。

    供「我的知识库范围内检索」等场景使用；"全部知识库"检索默认只用 get_public_kb_ids，
    私有库内容只在用户显式选中该库时按 can_view_kb 放行。
    """
    if user.role == "admin":
        return [row[0] for row in db.query(KnowledgeBase.id).all()]
    return [
        row[0]
        for row in db.query(KnowledgeBase.id)
        .filter(
            or_(
                KnowledgeBase.visibility == "public",
                KnowledgeBase.owner_id == user.id,
            )
        )
        .all()
    ]
