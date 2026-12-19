"""会话与问答编排服务（Day 30）

- 会话 CRUD：创建 / 列表 / 详情 / 删除（Conversation 隶属用户与知识库）
- ask：一次问答的完整落库编排——
    用户消息入库 -> QA 缓存命中判断 ->（未命中）generate_answer 生成并按 assistant message_id 写检索日志
    -> assistant 消息回填（答案 + citations_json + latency_ms）-> 写缓存
  引用构造、拒答判定、检索日志均复用既有模块（Day 24 log_retrieval / Day 27 generate_answer /
  Day 28 build_citations / Day 29 refusal），本模块只负责会话状态与缓存编排。
"""
from __future__ import annotations

import logging
from collections.abc import Iterator

from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.dependencies import get_public_kb_ids
from app.models import Conversation, KnowledgeBase, Message
from app.services.chat.rolling_summary import get_summary_for_prompt
from app.services.llm.siliconflow_service import LLMService
from app.services.rag import qa_cache
from app.services.rag.citation_service import build_citations
from app.services.rag.rag_service import AnswerResult, generate_answer
from app.services.rag.stream_service import answer_stream
from app.services.rerank.reranker_service import RerankerService
from app.services.retrieval.dense_retriever import DenseRetriever

logger = logging.getLogger(__name__)

DEFAULT_TITLE = "新会话"

# 流式未完成（生成中断 / 客户端断开）且未收到任何 token 时的占位文本，避免遗留空消息
INTERRUPTED_TEXT = "（本次回答已中断）"


def _event(event: str, data) -> dict:
    return {"event": event, "data": data}


def create_conversation(db: Session, user_id: int, kb_id: int | None, title: str = "") -> Conversation:
    """为用户创建会话；kb_id 为空表示不限定库的全库会话，标题留空用默认「新会话」。"""
    conv = Conversation(user_id=user_id, kb_id=kb_id, title=(title or DEFAULT_TITLE)[:200])
    db.add(conv)
    db.commit()
    db.refresh(conv)
    return conv


def list_conversations(db: Session, user_id: int) -> list[Conversation]:
    """返回某用户的会话，按创建时间倒序。"""
    return (
        db.query(Conversation)
        .filter(Conversation.user_id == user_id)
        .order_by(Conversation.created_at.desc())
        .all()
    )


def get_conversation(db: Session, conv_id: int) -> Conversation | None:
    return db.get(Conversation, conv_id)


def delete_conversation(db: Session, conv: Conversation) -> None:
    """删除会话；messages 经 ORM/DB 级联清除（retrieval_logs / feedbacks 随消息级联）。"""
    db.delete(conv)
    db.commit()


def _kb_version(db: Session, kb_id: int) -> int:
    kb = db.get(KnowledgeBase, kb_id)
    return (kb.version if kb is not None else 1) or 1


def _scope(db: Session, kb_id: int | None) -> tuple[int | str, int, int | list[int] | None]:
    """解析问答的检索范围与缓存维度（多租户加分项 6）。

    返回 (scope, scope_version, kb_ids)：
    - 单库会话：scope=kb_id、version=该库版本、kb_ids=[kb_id]（与历史行为一致）
    - 全库会话（kb_id=None）：检索收敛为公共库范围；缓存 scope="all"、
      version=全部公共库 version 之和（任一公共库变更即整体失效），QA 缓存可用
    """
    if kb_id is not None:
        return kb_id, _kb_version(db, kb_id), kb_id
    public_ids = get_public_kb_ids(db)
    if not public_ids:
        return "all", 0, []
    versions = (
        db.query(KnowledgeBase.id, KnowledgeBase.version)
        .filter(KnowledgeBase.id.in_(public_ids))
        .all()
    )
    agg = sum(int(v or 1) for _, v in versions)
    return "all", agg, public_ids


def _recent_history_messages(
    db: Session,
    conversation_id: int,
    *,
    limit: int | None = None,
    char_budget: int | None = None,
) -> list[Message]:
    """读取本会话最近窗口内的历史消息（不含本轮问题），按时间正序返回 ORM 列表。

    - 先按 id 倒序取最近 limit 条，再从新到旧按字符预算累计（放不下就丢弃更早的整条），
      最后翻转为时间正序；避免历史无限增长把 Prompt / Token 成本放大
    - 空内容消息（占位或中断遗留）跳过，保证 user/assistant 语义完整
    """
    limit = limit or settings.MAX_HISTORY_MESSAGES
    budget = char_budget or settings.MAX_HISTORY_CHARS
    rows = (
        db.query(Message)
        .filter(Message.conversation_id == conversation_id)
        .order_by(Message.id.desc())
        .limit(limit)
        .all()
    )
    picked: list[Message] = []
    used = 0
    for m in rows:
        content = (m.content or "").strip()
        if not content:
            continue
        if used + len(content) > budget:
            break
        picked.append(m)
        used += len(content)
    picked.reverse()
    return picked


def _recent_history(
    db: Session,
    conversation_id: int,
    *,
    limit: int | None = None,
    char_budget: int | None = None,
) -> list[dict]:
    """读取本会话最近若干条历史消息（dict 形式，供多轮上下文注入 Prompt）。"""
    picked = _recent_history_messages(db, conversation_id, limit=limit, char_budget=char_budget)
    return [{"role": m.role, "content": (m.content or "").strip()} for m in picked]


def ask(
    db: Session,
    conversation: Conversation,
    query: str,
    *,
    llm: LLMService | None = None,
    dense_retriever: DenseRetriever | None = None,
    reranker: RerankerService | None = None,
) -> dict:
    """一次问答：落库用户/assistant 消息 + 引用 + 检索日志 + QA 缓存。

    返回编排结果 dict（供 API 映射为 AskResult）：
      conversation_id / user_message_id / assistant_message_id / answer / refused / cache_hit /
      citations(list[dict]) / top_score / degraded / retrieval_ms / llm_ms / total_tokens
    """
    query = (query or "").strip()
    kb_id = conversation.kb_id
    scope, scope_version, kb_ids = _scope(db, kb_id)

    # 首个提问且标题仍为默认 -> 用问题作会话标题
    first = db.query(Message).filter(Message.conversation_id == conversation.id).count() == 0
    if first and (conversation.title or DEFAULT_TITLE) == DEFAULT_TITLE:
        conversation.title = query[:200] or DEFAULT_TITLE

    # 多轮上下文：在写入本轮消息之前取近期历史（追问的指代/省略靠它补齐）；
    # 历史超出窗口的更早消息压缩进滚动摘要，随 Prompt 注入（长对话不丢最开始的信息）
    recent = _recent_history_messages(db, conversation.id)
    history = [{"role": m.role, "content": (m.content or "").strip()} for m in recent]
    summary = get_summary_for_prompt(db, conversation, recent, llm=llm)

    user_msg = Message(conversation_id=conversation.id, role="user", content=query)
    db.add(user_msg)
    db.commit()
    db.refresh(user_msg)

    # 缓存 key 只含 query：带历史生成的答案不一定适用于其他会话，故只读不写（防跨会话串答）
    cached = qa_cache.get(query, scope, scope_version)
    if cached is not None:
        citations = cached.get("citations") or []
        a_msg = Message(
            conversation_id=conversation.id, role="assistant",
            content=cached.get("answer", ""), citations_json=citations,
        )
        db.add(a_msg)
        db.commit()
        db.refresh(a_msg)
        logger.info("QA 缓存命中 conv=%s scope=%s ver=%s", conversation.id, scope, scope_version)
        return {
            "conversation_id": conversation.id,
            "user_message_id": user_msg.id,
            "assistant_message_id": a_msg.id,
            "answer": a_msg.content,
            "refused": bool(cached.get("refused")),
            "cache_hit": True,
            "citations": citations,
            "top_score": cached.get("top_score"),
            "degraded": bool(cached.get("degraded", False)),
            "retrieval_ms": 0.0,
            "llm_ms": 0.0,
            "total_tokens": 0,
        }

    # 占位 assistant 消息（先提交拿 message_id，供 generate_answer 内 log_retrieval 关联）
    a_msg = Message(conversation_id=conversation.id, role="assistant", content="", citations_json=None)
    db.add(a_msg)
    db.commit()
    db.refresh(a_msg)

    ans: AnswerResult = generate_answer(
        query, kb_ids, db=db, llm=llm, dense_retriever=dense_retriever,
        reranker=reranker, message_id=a_msg.id, history=history, summary=summary,
    )
    citations = build_citations(ans.chunks, ans.doc_names)
    a_msg.content = ans.answer
    a_msg.citations_json = citations
    a_msg.latency_ms = int(round(ans.llm_ms)) if ans.llm_ms else None
    db.commit()
    db.refresh(a_msg)

    if not history and not summary:
        qa_cache.set(query, scope, scope_version, {
            "answer": ans.answer,
            "citations": citations,
            "refused": ans.refused,
            "top_score": ans.top_score,
            "degraded": ans.degraded,
        })

    return {
        "conversation_id": conversation.id,
        "user_message_id": user_msg.id,
        "assistant_message_id": a_msg.id,
        "answer": ans.answer,
        "refused": ans.refused,
        "cache_hit": False,
        "citations": citations,
        "top_score": ans.top_score,
        "degraded": ans.degraded,
        "retrieval_ms": ans.retrieval_ms,
        "llm_ms": ans.llm_ms,
        "total_tokens": ans.total_tokens,
    }


def ask_stream(
    db: Session,
    conversation: Conversation,
    query: str,
    *,
    llm: LLMService | None = None,
    dense_retriever: DenseRetriever | None = None,
    reranker: RerankerService | None = None,
    top_n: int | None = None,
) -> Iterator[dict]:
    """流式问答的落库编排：与 ask() 同构（先占位后回填），但答案逐段 yield。

    事件序列：meta ->（命中：token/citations/done）或 answer_stream 的原样事件。
    meta 携带 conversation_id / message_id，供前端持有会话以便续问与恢复历史。

    无论正常结束、生成中断还是客户端断开（GeneratorExit），都会回填 assistant 消息为
    已生成的部分（无内容则记 INTERRUPTED_TEXT），绝不遗留空消息行。
    全库会话（kb_id=None）检索收敛为公共库范围，QA 缓存 scope="all"（版本取公共库 version 之和）。
    """
    query = (query or "").strip()
    kb_id = conversation.kb_id
    scope, scope_version, kb_ids = _scope(db, kb_id)

    # 首个提问且标题仍为默认 -> 用问题作会话标题
    first = db.query(Message).filter(Message.conversation_id == conversation.id).count() == 0
    if first and (conversation.title or DEFAULT_TITLE) == DEFAULT_TITLE:
        conversation.title = query[:200] or DEFAULT_TITLE
        db.commit()

    # 多轮上下文：在写入本轮消息之前取近期历史（追问的指代/省略靠它补齐）；
    # 历史超出窗口的更早消息压缩进滚动摘要，随 Prompt 注入（长对话不丢最开始的信息）
    recent = _recent_history_messages(db, conversation.id)
    history = [{"role": m.role, "content": (m.content or "").strip()} for m in recent]
    summary = get_summary_for_prompt(db, conversation, recent, llm=llm)

    # 用户消息与占位 assistant 消息一次提交（少一次 DB 往返，meta 事件更早发出）
    user_msg = Message(conversation_id=conversation.id, role="user", content=query)
    db.add(user_msg)
    # 占位 assistant 消息（提交拿 message_id，供 answer_stream 内 log_retrieval 关联）
    a_msg = Message(conversation_id=conversation.id, role="assistant", content="", citations_json=None)
    db.add(a_msg)
    db.commit()
    db.refresh(user_msg)
    db.refresh(a_msg)

    parts: list[str] = []
    citations: list = []
    done: dict = {}
    finalized = False

    def _finalize(*, cache: bool = True) -> None:
        """回填 assistant 消息（幂等）：结束 / 中断 / 断开只会真正写一次。"""
        nonlocal finalized
        if finalized:
            return
        finalized = True
        answer = "".join(parts)
        a_msg.content = answer or INTERRUPTED_TEXT
        a_msg.citations_json = citations or None
        llm_ms = done.get("llm_ms")
        a_msg.latency_ms = int(round(llm_ms)) if llm_ms else None
        db.commit()
        # 缓存 key 只含 query：带历史生成的答案不一定适用于其他会话，故只读不写（防跨会话串答）
        if (cache and scope is not None and answer and not history and not summary
                and not done.get("error")):
            qa_cache.set(query, scope, scope_version, {
                "answer": answer,
                "citations": citations,
                "refused": bool(done.get("refused")),
                "top_score": done.get("top_score"),
                "degraded": bool(done.get("degraded", False)),
            })

    try:
        yield _event("meta", {
            "conversation_id": conversation.id,
            "message_id": a_msg.id,
            "user_message_id": user_msg.id,
            "kb_id": kb_id,
        })

        cached = qa_cache.get(query, scope, scope_version) if scope is not None else None
        if cached is not None:
            answer = cached.get("answer", "")
            citations = cached.get("citations") or []
            parts.append(answer)
            done = {
                "refused": bool(cached.get("refused")),
                "cache_hit": True,
                "answer_chars": len(answer),
                "evidence_count": len(citations),
                "citations_count": len(citations),
                "top_score": cached.get("top_score"),
                "degraded": bool(cached.get("degraded", False)),
                "retrieval_ms": 0.0,
                "llm_ms": 0.0,
            }
            logger.info("SSE QA 缓存命中 conv=%s scope=%s ver=%s", conversation.id, scope, scope_version)
            yield _event("token", answer)
            yield _event("citations", citations)
            yield _event("done", done)
            _finalize(cache=False)  # 命中不再回写缓存
            return

        for ev in answer_stream(
            query, kb_ids, db=db, llm=llm, dense_retriever=dense_retriever,
            reranker=reranker, top_n=top_n, message_id=a_msg.id, history=history,
            summary=summary,
        ):
            etype, data = ev["event"], ev["data"]
            if etype == "token":
                parts.append(data)
            elif etype == "citations":
                citations = data or []
            elif etype == "done":
                done = data or {}
            yield ev
        _finalize()
    finally:
        # 覆盖生成器被提前关闭（客户端断开）与异常传播两条路径
        _finalize()
