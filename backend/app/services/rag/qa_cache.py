"""QA 答案缓存（Day 30，Redis）

Key = ``qa:{scope}:{scope_version}:{sha256(query)}``，TTL 默认 1 小时。

- scope：单库时为 kb_id（int）；「全部公共知识库」时为 "all"（多租户加分项 6）
- scope_version：单库取 kb.version（文档增删 / reindex 时递增，旧 key 自然失效）；
  "all" 取全部公共库 version 之和（任一公共库变更都会使聚合版本变化）
- kb_id 纳入 Key（修正计划中仅用 kb_version 的跨库碰撞风险：各知识库 version 均从 1 起）
- **scope 为 None（无库范围）时不走缓存**；Redis 不可用或读写 / 序列化异常一律静默降级
  （读返回未命中、写直接跳过），绝不阻断问答链路
"""
from __future__ import annotations

import hashlib
import json
import logging

from app.core.config import settings
from app.core.redis import redis_client

logger = logging.getLogger(__name__)


def _key(scope: int | str | None, scope_version: int, query: str) -> str:
    """构造缓存 Key：qa:{scope}:{scope_version}:{sha256(query)}"""
    h = hashlib.sha256((query or "").encode("utf-8")).hexdigest()
    return f"qa:{scope}:{scope_version}:{h}"


def get(query: str, scope: int | str | None, scope_version: int) -> dict | None:
    """读取缓存；未命中、缓存关闭、范围为 None 或任何异常均返回 None（降级到实时生成）。"""
    if not settings.QA_CACHE_ENABLED or scope is None:
        return None
    key = _key(scope, scope_version, query)
    try:
        raw = redis_client.get(key)
    except Exception:  # noqa: BLE001 - Redis 不可用时降级
        logger.warning("QA 缓存读取失败，降级为未命中 key=%s", key, exc_info=True)
        return None
    if raw is None:
        return None
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        logger.warning("QA 缓存反序列化失败，丢弃 key=%s", key)
        return None
    return data if isinstance(data, dict) else None


def set(query: str, scope: int | str | None, scope_version: int, payload: dict, ttl: int | None = None) -> None:
    """写入缓存；缓存关闭、范围为 None 或异常时静默跳过。ttl 缺省取 settings.QA_CACHE_TTL_SECONDS。"""
    if not settings.QA_CACHE_ENABLED or scope is None:
        return
    key = _key(scope, scope_version, query)
    ttl = ttl if ttl is not None else settings.QA_CACHE_TTL_SECONDS
    try:
        redis_client.set(key, json.dumps(payload, ensure_ascii=False), ex=ttl)
    except Exception:  # noqa: BLE001 - Redis 不可用时不影响问答结果
        logger.warning("QA 缓存写入失败，跳过 key=%s", key, exc_info=True)
