"""健康检查路由

GET /health：返回应用自身及 MySQL / Redis 的连通状态。
基础服务未启动时整体 status=degraded，但 HTTP 仍返回 200，
便于开发阶段（Docker 未启动）也能验证应用骨架正常。
"""
from fastapi import APIRouter
from sqlalchemy import text

from app.core.config import settings
from app.core.database import engine
from app.core.redis import check_redis
from app.schemas.common import HealthComponent, HealthResponse

router = APIRouter(tags=["health"])


def _check_mysql() -> HealthComponent:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return HealthComponent(status="up")
    except Exception as exc:  # noqa: BLE001
        return HealthComponent(status="down", detail=str(exc)[:200])


@router.get("/health", response_model=HealthResponse, summary="健康检查")
def health() -> HealthResponse:
    mysql = _check_mysql()
    redis_ok = check_redis()
    redis = HealthComponent(status="up" if redis_ok else "down")
    overall = "ok" if mysql.status == "up" and redis_ok else "degraded"
    return HealthResponse(
        status=overall,
        app=settings.APP_NAME,
        env=settings.APP_ENV,
        mysql=mysql,
        redis=redis,
    )
