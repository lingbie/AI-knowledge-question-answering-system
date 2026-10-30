"""MySQL 数据库连接模块

提供 SQLAlchemy 引擎、会话工厂以及 FastAPI 依赖 get_db。
"""
from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings

engine = create_engine(
    settings.DATABASE_URL,
    pool_pre_ping=True,   # 取连接前先探活，避免 MySQL 8 小时超时断连
    pool_size=10,
    max_overflow=20,
    pool_recycle=3600,
    echo=False,  # 如需打印 SQL 可改为 settings.APP_DEBUG
    # 连接超时 3 秒：避免 MySQL 未启动时 /health 探测长时间阻塞
    connect_args={"connect_timeout": 3},
)

SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)


class Base(DeclarativeBase):
    """所有 ORM 模型的基类"""


def get_db() -> Generator[Session, None, None]:
    """FastAPI 依赖：为每个请求提供独立的数据库会话"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
