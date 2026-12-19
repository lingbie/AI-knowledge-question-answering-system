"""多轮对话滚动摘要（长对话早期信息保留）

触发条件：本会话最近历史窗口（MAX_HISTORY_MESSAGES / MAX_HISTORY_CHARS）装不下全部消息时，
被丢弃的更早消息由 LLM 压缩成一段摘要，存入 conversations.summary；
摘要随生成 Prompt 注入（build_rag_messages 的 summary 参数），让模型在长对话中仍能感知
最开始的目标、关键事实与结论。

- 增量更新：conversations.summary_upto_message_id 记录已覆盖的最后一条消息 id，不重复摘要
- 失败降级：LLM 异常 / 输出为空时保留旧摘要并继续问答，不阻断链路
- 仅注入生成 Prompt，不参与检索；检索改写仍使用最近几轮历史
"""
from __future__ import annotations

import logging

from sqlalchemy.orm import Session

from app.core.config import settings
from app.models import Conversation, Message
from app.services.llm.siliconflow_service import LLMService

logger = logging.getLogger(__name__)

# 单条消息进入摘要 Prompt 前的截断长度，避免早期超长回答把摘要输入撑大
_MSG_CHARS = 400

_default_llm = LLMService()


def _format_older(rows: list[Message]) -> str:
    """把早期消息格式化为「用户：... / 助手：...」多行文本（单条超长截断）。"""
    lines: list[str] = []
    for m in rows:
        role = "用户" if m.role == "user" else "助手"
        content = (m.content or "").strip()
        if len(content) > _MSG_CHARS:
            content = content[:_MSG_CHARS] + "…"
        lines.append(f"{role}：{content}")
    return "\n".join(lines)


def _summarize(
    existing: str | None, rows: list[Message], *, llm: LLMService | None = None
) -> str | None:
    """把已有摘要与新增早期消息合并为新摘要；失败返回 None（调用方保留旧摘要）。"""
    max_chars = settings.ROLLING_SUMMARY_MAX_CHARS
    system = (
        "你是对话摘要助手。请把【已有摘要】与【新增早期对话】合并成一段简洁的中文摘要，"
        "保留用户的核心目标、关键事实、结论、专有名词与约定，不编造、不遗漏早期重要信息。"
        f"只输出摘要正文，不超过 {max_chars} 字。"
    )
    user = (
        f"【已有摘要】\n{existing.strip() if existing else '（无）'}\n\n"
        f"【新增早期对话】\n{_format_older(rows)}"
    )
    svc = llm or _default_llm
    try:
        resp = svc.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=settings.ROLLING_SUMMARY_MAX_TOKENS,
            temperature=0.1,
        )
    except Exception:  # noqa: BLE001 - 摘要失败不得阻断问答
        logger.warning("滚动摘要生成失败，沿用旧摘要", exc_info=True)
        return None
    text = (resp.content or "").strip()
    if not text:
        logger.warning("滚动摘要输出为空，沿用旧摘要")
        return None
    return text[:max_chars]


def get_summary_for_prompt(
    db: Session,
    conversation: Conversation,
    recent: list[Message],
    *,
    llm: LLMService | None = None,
) -> str | None:
    """读取并（必要时）增量更新会话滚动摘要，返回应注入 Prompt 的摘要文本。

    - recent：本次直接注入 Prompt 的最近窗口消息（按 id 升序）
    - 待摘要消息 = 本会话 id > summary_upto_message_id 且 id < recent 最早一条（recent 为空
      则取全部更早消息）的非空消息，即被历史窗口丢弃/尚未覆盖的部分
    - 无新增更早消息或功能关闭：直接返回已有摘要（不调 LLM）
    - LLM 失败 / 输出为空：返回旧摘要，不更新游标（下轮再试）
    """
    existing = (conversation.summary or "").strip() or None
    if not settings.ROLLING_SUMMARY_ENABLED:
        return existing

    upto = conversation.summary_upto_message_id or 0
    cutoff = min((m.id for m in recent), default=None)
    query = db.query(Message).filter(
        Message.conversation_id == conversation.id,
        Message.id > upto,
    )
    if cutoff is not None:
        query = query.filter(Message.id < cutoff)
    rows = [m for m in query.order_by(Message.id.asc()).all() if (m.content or "").strip()]
    if not rows:
        return existing

    updated = _summarize(existing, rows, llm=llm)
    if updated is None:
        return existing

    conversation.summary = updated
    # recent 非空时游标推进到窗口边界前一位（空消息也视为已处理）；否则覆盖到已摘要的最后一条
    conversation.summary_upto_message_id = (cutoff - 1) if cutoff is not None else rows[-1].id
    try:
        db.commit()
    except Exception:  # noqa: BLE001 - 落库失败回退内存状态，不阻断问答
        logger.warning("滚动摘要落库失败", exc_info=True)
        db.rollback()
        conversation.summary = existing
        return existing
    logger.info(
        "滚动摘要已更新 conv=%s 覆盖到消息 id=%s 摘要长度=%d",
        conversation.id, conversation.summary_upto_message_id, len(updated),
    )
    return updated
