"""索引任务状态（Day 14）

用 Redis 缓存「文档建库 / 知识库重建」的进度状态，供前端轮询与幂等判断。
Redis 不可用时优雅降级：读写静默失败并记 warning，绝不阻断主入库/建库流程。

Key 约定：
- 文档级：index:doc:{document_id}
- 知识库级：index:kb:{kb_id}
Value：JSON 字符串，含 state / 计数 / error / updated_at，TTL 24h。
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

from app.core.redis import redis_client

logger = logging.getLogger(__name__)

_DOC_KEY = "index:doc:{}"
_KB_KEY = "index:kb:{}"
_TTL = 3600 * 24  # 状态保留 24 小时

# 状态机取值
PENDING = "pending"
INDEXING = "indexing"
COMPLETED = "completed"
FAILED = "failed"
UNKNOWN = "unknown"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _set(key: str, payload: dict) -> None:
    try:
        payload = {**payload, "updated_at": _now()}
        redis_client.set(key, json.dumps(payload, ensure_ascii=False), ex=_TTL)
    except Exception:  # noqa: BLE001
        logger.warning("写入索引状态失败 key=%s（Redis 不可用？）", key)


def _get(key: str) -> dict | None:
    try:
        raw = redis_client.get(key)
        return json.loads(raw) if raw else None
    except Exception:  # noqa: BLE001
        logger.warning("读取索引状态失败 key=%s（Redis 不可用？）", key)
        return None


def _delete(key: str) -> None:
    try:
        redis_client.delete(key)
    except Exception:  # noqa: BLE001
        logger.warning("删除索引状态失败 key=%s（Redis 不可用？）", key)


# ---------------- 文档级 ----------------

def set_doc_status(
    document_id: int,
    state: str,
    *,
    chunk_count: int | None = None,
    vector_count: int | None = None,
    error: str | None = None,
) -> None:
    _set(
        _DOC_KEY.format(document_id),
        {"state": state, "chunk_count": chunk_count, "vector_count": vector_count, "error": error},
    )


def get_doc_status(document_id: int) -> dict | None:
    return _get(_DOC_KEY.format(document_id))


def clear_doc_status(document_id: int) -> None:
    _delete(_DOC_KEY.format(document_id))


# ---------------- 知识库级 ----------------

def set_kb_status(
    kb_id: int,
    state: str,
    *,
    total_vectors: int | None = None,
    doc_count: int | None = None,
    error: str | None = None,
) -> None:
    _set(
        _KB_KEY.format(kb_id),
        {"state": state, "total_vectors": total_vectors, "doc_count": doc_count, "error": error},
    )


def get_kb_status(kb_id: int) -> dict | None:
    return _get(_KB_KEY.format(kb_id))


def clear_kb_status(kb_id: int) -> None:
    _delete(_KB_KEY.format(kb_id))
