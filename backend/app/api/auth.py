"""认证路由

POST /api/auth/register：手机号注册（角色恒为 student，多租户加分项 6）
POST /api/auth/login   ：账号密码登录（用户名 / 手机号双通道，兼容旧 username 字段与 admin 账号）
GET  /api/auth/me      ：返回当前登录用户信息
"""
import re

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.dependencies import get_current_active_user
from app.core.security import create_access_token, hash_password, verify_password
from app.models import User
from app.schemas.auth import LoginRequest, RegisterRequest, TokenResponse, UserOut

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post(
    "/register",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
    summary="用户注册（手机号）",
)
def register(payload: RegisterRequest, db: Session = Depends(get_db)) -> TokenResponse:
    """手机号 + 用户名 + 密码注册，成功即登录（直接签发 JWT）。

    - 手机号与用户名全局唯一，重复分别返回 409
    - 注册账号角色恒为 student、状态 active（管理员账号只能由运维在库中创建）
    - 密码 bcrypt 哈希存储，复用 core.security.hash_password
    """
    if db.query(User).filter(User.phone == payload.phone).first() is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"该手机号已注册：{payload.phone}",
        )
    if db.query(User).filter(User.username == payload.username).first() is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"用户名已存在：{payload.username}",
        )

    user = User(
        phone=payload.phone,
        username=payload.username,
        password_hash=hash_password(payload.password),
        role="student",
        status="active",
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    token = create_access_token(user.id, extra={"role": user.role})
    return TokenResponse(access_token=token, user=UserOut.model_validate(user))


@router.post("/login", response_model=TokenResponse, summary="用户登录")
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> TokenResponse:
    """校验账号密码，签发 JWT。账号不存在或密码错误统一返回 401，避免枚举用户名。

    双通道（多租户加分项 6）：账号为 11 位手机号时优先按 phone 查，未命中再按
    username 查；否则直接按 username 查。存量 admin/admin123 登录行为不变。
    """
    account = payload.username.strip()
    user = None
    if re.fullmatch(r"1[3-9]\d{9}", account):
        user = db.query(User).filter(User.phone == account).first()
    if user is None:
        user = db.query(User).filter(User.username == account).first()

    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="用户名或密码错误",
        )
    if user.status != "active":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="账号已被禁用，请联系管理员",
        )

    token = create_access_token(user.id, extra={"role": user.role})
    return TokenResponse(access_token=token, user=UserOut.model_validate(user))


@router.get("/me", response_model=UserOut, summary="获取当前登录用户")
def me(current_user: User = Depends(get_current_active_user)) -> UserOut:
    return UserOut.model_validate(current_user)
