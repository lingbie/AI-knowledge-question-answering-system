"""知识库版本流水服务（缺陷修复：kb.version 原先只是个用于缓存失效的整数，无任何可追溯记录）

职责：
- bump_version：递增 kb.version 并在同一事务写一条 kb_version_logs，返回新版本号
- log_creation：建库时补第一条流水（v0 -> v1，action=create），让版本历史有起点
- list_versions：按版本倒序取流水，供 API 与前端时间线展示

并发安全：kb.version 的递增靠 UPDATE 语句持有的行锁串行化。两个事务可能先读到相同的
prev，后提交的那个因写入重复的 (kb_id, version) 而被唯一约束拦下；rollback 会结束当前事务，
重试时自动开启新事务并取到最新快照，因此能算出正确的下一个版本号（无需 expire_all，
REPEATABLE READ 下在同一事务内重读也看不到对方已提交的值）。仍失败则只记告警，
不阻断入库/删除主链路（版本号已被对方事务推进，缓存失效语义不受影响）。

本模块不做回滚：流水只记录「变更事实」，不保存历史 chunk 正文与向量副本。
"""
from __future__ import annotations

import logging

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models import KbVersionLog, KnowledgeBase

logger = logging.getLogger(__name__)

# 流水摘要入库前的截断长度（与模型 String(500) 一致）
DETAIL_MAX = 500


def bump_version(
    db: Session,
    kb_id: int,
    *,
    action: str,
    detail: str = "",
    operator_id: int | None = None,
    document_id: int | None = None,
    max_retry: int = 2,
) -> int | None:
    """递增知识库版本号并记录一条版本流水；知识库不存在返回 None。

    action 取值须落在 KbVersionLog.action 枚举内：document_add / document_delete / reindex。
    注意：本函数自行 commit，调用方应先提交自己的业务变更（如删文档），否则一旦
    流水写入需重试，rollback 会连带把业务变更一并回滚。
    """
    for attempt in range(1, max_retry + 1):
        kb = db.get(KnowledgeBase, kb_id)
        if kb is None:
            return None
        prev = kb.version or 1
        kb.version = prev + 1
        db.add(
            KbVersionLog(
                kb_id=kb_id,
                version=kb.version,
                prev_version=prev,
                action=action,
                detail=(detail or "")[:DETAIL_MAX],
                operator_id=operator_id,
                document_id=document_id,
            )
        )
        try:
            db.commit()
        except IntegrityError:
            # (kb_id, version) 被并发事务抢先写入：回滚重读后重试
            db.rollback()
            logger.warning(
                "版本流水并发冲突，重试 %d/%d kb_id=%s action=%s", attempt, max_retry, kb_id, action
            )
            continue
        except Exception:  # noqa: BLE001 - 版本记录失败不得影响入库/删除主流程
            db.rollback()
            logger.warning("版本流水写入失败 kb_id=%s action=%s", kb_id, action, exc_info=True)
            return None
        return kb.version
    return None


def log_creation(db: Session, kb_id: int, *, operator_id: int | None, name: str = "") -> None:
    """建库基线流水：v0 -> v1（action=create），失败只告警，不回滚建库事务。"""
    kb = db.get(KnowledgeBase, kb_id)
    if kb is None:
        return None
    db.add(
        KbVersionLog(
            kb_id=kb_id,
            version=kb.version or 1,
            prev_version=0,
            action="create",
            detail=f"创建知识库「{name or kb.name}」"[:DETAIL_MAX],
            operator_id=operator_id,
        )
    )
    try:
        db.commit()
    except Exception:  # noqa: BLE001
        db.rollback()
        logger.warning("建库基线流水写入失败 kb_id=%s", kb_id, exc_info=True)


def list_versions(db: Session, kb_id: int, *, limit: int = 50) -> list[KbVersionLog]:
    """按版本号倒序返回流水（最新在前）；limit 由 API 层限定。"""
    return (
        db.query(KbVersionLog)
        .filter(KbVersionLog.kb_id == kb_id)
        .order_by(KbVersionLog.version.desc())
        .limit(limit)
        .all()
    )
