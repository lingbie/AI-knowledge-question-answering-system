"""core/security 核心单元测试（Day 35 补充）

覆盖认证安全核心：
- 密码哈希：加盐唯一、verify 匹配/不匹配
- JWT：签发-解析往返、sub/extra/exp 声明、篡改/过期/错误密钥 -> decode 返回 None

纯单元测试，无需 MySQL/Redis/Qdrant。
运行：.\\venv\\Scripts\\python.exe -m pytest tests/test_security.py -v
"""
import time
from datetime import datetime, timedelta, timezone

from jose import jwt

from app.core.config import settings
from app.core.security import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)


def test_hash_and_verify_password():
    """明文 -> bcrypt 哈希可校验；错误明文不匹配。"""
    h = hash_password("s3cret-pass")
    assert h != "s3cret-pass"
    assert h.startswith("$2")  # bcrypt 哈希前缀
    assert verify_password("s3cret-pass", h) is True
    assert verify_password("wrong-pass", h) is False


def test_hash_password_is_salted_unique():
    """同一明文两次哈希结果不同（bcrypt 随机盐）。"""
    assert hash_password("same") != hash_password("same")


def test_create_token_roundtrip_and_claims():
    """签发的 token 可解析，含 sub/extra 声明与未来过期时间。"""
    tok = create_access_token(42, extra={"role": "admin"})
    payload = decode_access_token(tok)
    assert payload is not None
    assert payload["sub"] == "42"
    assert payload["role"] == "admin"
    assert "exp" in payload
    assert payload["exp"] > time.time()  # 尚未过期


def test_decode_tampered_token_returns_none():
    """签名被篡改 -> 校验失败返回 None（不抛异常）。"""
    tok = create_access_token(1)
    bad = tok + "X"  # 破坏签名段
    assert decode_access_token(bad) is None


def test_decode_expired_token_returns_none():
    """已过期 token -> 返回 None。"""
    expire = datetime.now(timezone.utc) - timedelta(minutes=1)
    tok = jwt.encode(
        {"sub": "1", "exp": expire},
        settings.SECRET_KEY,
        algorithm=settings.JWT_ALGORITHM,
    )
    assert decode_access_token(tok) is None


def test_decode_token_wrong_secret_returns_none():
    """用其它密钥签发的 token（本系统密钥无法验证）-> 返回 None。"""
    tok = jwt.encode(
        {"sub": "1", "exp": datetime.now(timezone.utc) + timedelta(minutes=5)},
        "not-the-real-secret",
        algorithm=settings.JWT_ALGORITHM,
    )
    assert decode_access_token(tok) is None
