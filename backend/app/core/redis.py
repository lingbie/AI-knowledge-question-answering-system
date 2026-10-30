"""Redis 连接模块

提供全局 Redis 客户端与 FastAPI 依赖 get_redis。
用途：QA 缓存（qa:{kb_version}:{query_hash}）、索引任务状态。
"""
import redis
from redis.backoff import NoBackoff
from redis.retry import Retry

from app.core.config import settings

redis_client = redis.Redis(
    host=settings.REDIS_HOST,
    port=settings.REDIS_PORT,
    db=settings.REDIS_DB,
    decode_responses=True,
    socket_connect_timeout=2,
    socket_timeout=3,
    # 禁用重试（retries=0）：redis-py 默认重试会在端口被黑洞时
    # 造成 /health 探测阻塞 ~25s；置 0 后最差 2s 内快速失败。
    retry=Retry(NoBackoff(), 0),
)


def get_redis() -> redis.Redis:
    """FastAPI 依赖：返回 Redis 客户端"""
    return redis_client


def check_redis() -> bool:
    """连通性检查（用于 /health）"""
    try:
        return redis_client.ping()
    except redis.RedisError:
        return False
