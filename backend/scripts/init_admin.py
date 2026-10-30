"""初始化默认管理员账号

用法（在 backend 目录下，需 MySQL 已启动且已执行迁移）：
    python -m scripts.init_admin

幂等：若 admin 已存在则跳过，不覆盖已有密码。
"""
from app.core.database import SessionLocal
from app.core.security import hash_password
from app.models import User

DEFAULT_ADMIN_USERNAME = "admin"
DEFAULT_ADMIN_PASSWORD = "admin123"


def init_admin() -> None:
    with SessionLocal() as db:
        existing = db.query(User).filter(User.username == DEFAULT_ADMIN_USERNAME).first()
        if existing:
            print(f"[skip] 管理员 {DEFAULT_ADMIN_USERNAME} 已存在 (id={existing.id})")
            return
        admin = User(
            username=DEFAULT_ADMIN_USERNAME,
            password_hash=hash_password(DEFAULT_ADMIN_PASSWORD),
            role="admin",
            status="active",
        )
        db.add(admin)
        db.commit()
        print(f"[ok] 已创建管理员 {DEFAULT_ADMIN_USERNAME} (id={admin.id})，初始密码 {DEFAULT_ADMIN_PASSWORD}")


if __name__ == "__main__":
    init_admin()
