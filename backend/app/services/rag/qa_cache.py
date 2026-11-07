"""QA 答案缓存（Day 30，Redis）

Key = ``qa:{kb_id}:{kb_version}:{sha256(query)}``，TTL 默认 1 小时。

- kb_id 纳入 Key（修正计划中仅用 kb_version 的跨库碰撞风险：各知识库 version 均从 1 起）
- kb.version 在文档增删 / reindex 时递增（Day 14），旧 version 的 key 因不再被读而自然过期失效
- **kb_id 为 None（全库问答）时不走缓存**：失效域横跨多个知识库，单一 kb.version 无法表达“哪个库变了”，
  宁可不缓存也不能返回陈旧答案；全库问答仍正常落库，仅失去缓存加速
- Redis 不可用或读写 / 序列化异常一律静默降级（读返回未命中、写直接跳过），绝不阻断问答链路
"""
from __future__ import annotations

import hashlib
import json
import logging

from app.core.config import settings
from app.core.redis import redis_client

logger = logging.getLogger(__name__)


def _key(kb_id: int | None, kb_version: int, query: str) -> str:
    """构造缓存 Key：qa:{kb_id}:{kb_version}:{sha256(query)}"""
    h = hashlib.sha256((query or "").encode("utf-8")).hexdigest()
    return f"qa:{kb_id}:{kb_version}:{h}"


def get(query: str, kb_id: int | None, kb_version: int) -> dict | None:
    """读取缓存；未命中、缓存关闭、全库问答或任何异常均返回 None（降级到实时生成）。"""
    if not settings.QA_CACHE_ENABLED or kb_id is None:
        return None
    key = _key(kb_id, kb_version, query)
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


def set(query: str, kb_id: int | None, kb_version: int, payload: dict, ttl: int | None = None) -> None:
    """写入缓存；缓存关闭、全库问答或异常时静默跳过。ttl 缺省取 settings.QA_CACHE_TTL_SECONDS。"""
    if not settings.QA_CACHE_ENABLED or kb_id is None:
        return
    key = _key(kb_id, kb_version, query)
    ttl = ttl if ttl is not None else settings.QA_CACHE_TTL_SECONDS
    try:
        redis_client.set(key, json.dumps(payload, ensure_ascii=False), ex=ttl)
    except Exception:  # noqa: BLE001 - Redis 不可用时不影响问答结果
        logger.warning("QA 缓存写入失败，跳过 key=%s", key, exc_info=True)
